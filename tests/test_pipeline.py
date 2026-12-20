"""Автотесты верификации пайплайна обучения TDNN-F + Chain LF-MMI и расширений ruasr2.

Все тесты работают полностью оффлайн на синтетических 1–2-секундных WAV.
Тесты численного паритета с PyTorch автоматически выполняются в окружении ``.venv-train``
и корректно пропускаются (``skipTest``) в боевом CPU-окружении ``.venv`` без PyTorch.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from ruasr2 import MFCC, Model, Stream
from ruasr2.context import Stats, accumulate_alignment
from ruasr2.evaluate import dataset as read_dataset
from ruasr2.g2p import g2p_variants, g2p_word
from ruasr2.graph import bigram, export, lexicon, repack_graph
from ruasr2.network import Network
from ruasr2.objective import context_loop, lf_mmi, phone_loop, transcript
from ruasr2.package import validate
from training.build_audio_corpus import (
    CorpusBuilder,
    export_kaldi_splits,
    filter_utterance,
    to_pcm16_mono_16k,
)
from training.build_lm_lexicon import (
    build_lm_and_lexicon,
    parse_args as parse_lm_args,
    parse_stress_dict,
)
from training.torch_lfmmi import _fb_nogil
from training.torch_tdnnf import (
    PROFILES,
    AudioAugmenter,
    apply_spec_augment,
    resolve_profile,
)
from training.train_pipeline import (
    RUSSIAN_PHONE_GROUPS,
    _subtract_alignment_stats,
    load_triphone_stats,
    parse_stages,
    save_triphone_stats,
    stage_tree,
)
from training.tune_decoder import _release_model, tune_decoder

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def _synthetic_speech(
    duration_sec: float = 1.4,
    freq_hz: float = 260.0,
    amp: float = 0.25,
    noise_std: float = 0.005,
    seed: int = 42,
) -> np.ndarray:
    """Генерирует синтетический речеподобный сигнал 16 кГц PCM16 с реалистичным фоном (-46 dBFS)."""
    n = int(round(duration_sec * 16000))
    t = np.arange(n, dtype=np.float32) / 16000.0
    rng = np.random.default_rng(seed + int(round(freq_hz)))
    sig = amp * (
        0.6 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.3 * np.sin(2.0 * np.pi * (2.3 * freq_hz) * t)
        + 0.1 * np.sin(2.0 * np.pi * (4.1 * freq_hz) * t)
    )
    if noise_std > 0.0:
        sig = sig + rng.normal(0.0, noise_std, size=n).astype(np.float32)
    return to_pcm16_mono_16k(sig, 16000)


class TestG2PVariants(unittest.TestCase):
    def test_g2p_word_unchanged_and_43_phone_inventory(self) -> None:
        # Проверяем сохранность базового поведения g2p_word.
        self.assertEqual(g2p_word("молоко"), ["m", "o", "l", "o", "k", "o"])
        self.assertEqual(g2p_word("берёза"), ["bj", "e", "rj", "o", "z", "a"])
        self.assertEqual(g2p_word("дом"), ["d", "o", "m"])
        self.assertIsNone(g2p_word("hello123"))

        allowed = {
            "a", "e", "i", "o", "u", "y",
            "b", "bj", "v", "vj", "g", "gj", "d", "dj", "z", "zj",
            "k", "kj", "l", "lj", "m", "mj", "n", "nj", "p", "pj",
            "r", "rj", "s", "sj", "t", "tj", "f", "fj", "h", "hj",
            "zh", "sh", "ts", "ch", "sch", "j",
        }
        for w in ("молоко", "берёза", "переход", "вода", "окно", "жена", "трёхколёсный", "сегодня"):
            for variant in g2p_variants(w):
                self.assertTrue(set(variant).issubset(allowed), (w, variant))

    def test_known_stress_yo_akanie_ikanie(self) -> None:
        # Известное ударение: безударное о -> a + канонический.
        self.assertEqual(
            g2p_variants("молоко", stress_vowel_idx=2),
            [["m", "a", "l", "a", "k", "o"], ["m", "o", "l", "o", "k", "o"]],
        )
        # Буква «ё» автоматически задаёт ударение: безударное е после мягкого -> i.
        self.assertEqual(
            g2p_variants("берёза"),
            [["bj", "i", "rj", "o", "z", "a"], ["bj", "e", "rj", "o", "z", "a"]],
        )
        # В сложных словах с двумя «ё» первая «ё» не должна редуцироваться в «a».
        v_yo = g2p_variants("трёхколёсный")
        self.assertEqual(v_yo[0][2], "o")
        # После твёрдого согласного «ж» буква «е» не переходит в «i».
        self.assertEqual(g2p_variants("жена", stress_vowel_idx=1), [["zh", "e", "n", "a"]])
        # Неизвестное ударение: 1 гласная -> 1 вариант, 2+ гласных с «о» -> 2 варианта.
        self.assertEqual(g2p_variants("дом"), [["d", "o", "m"]])
        self.assertEqual(
            g2p_variants("вода"),
            [["v", "o", "d", "a"], ["v", "a", "d", "a"]],
        )
        self.assertEqual(
            g2p_variants("окно"),
            [["o", "k", "n", "o"], ["a", "k", "n", "o"]],
        )
        self.assertEqual(g2p_variants("123"), [])
        self.assertEqual(g2p_variants("ъ"), [])
        self.assertEqual(g2p_variants("ь"), [])
        self.assertEqual(g2p_variants("вода", max_variants=0), [])


class TestBigramAndRepackGraph(unittest.TestCase):
    def test_bigram_pruning_exact_normalization(self) -> None:
        sentences = [
            ["привет", "мир"],
            ["привет", "мир"],
            ["привет", "дом"],
            ["дом", "вода"],
            ["вода", "молоко"],
            ["мир", "привет"],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            arpa = Path(tmp) / "lm.arpa"
            unigram, explicit, backoff = bigram(sentences, arpa, min_bigram_count=2, discount=0.75)
            self.assertAlmostEqual(sum(unigram.values()), 1.0, places=12)
            # Для КАЖДОЙ истории сумма вероятностей по всему словарю обязана равняться 1.0.
            for hist, bow in backoff.items():
                total_p = sum(
                    explicit[hist].get(w, bow * unigram[w]) for w in unigram
                )
                self.assertAlmostEqual(total_p, 1.0, places=12, msg=f"history={hist}")
            # Редкая пара ("привет", "дом") (count=1) отсечена, частая ("привет", "мир") (count=2) осталась.
            self.assertIn("мир", explicit["привет"])
            self.assertNotIn("дом", explicit["привет"])
            # Заголовок ngram 2= соответствует фактическому числу записанных биграмм.
            text = arpa.read_text(encoding="utf8")
            expected_2g = sum(len(row) for row in explicit.values())
            self.assertIn(f"ngram 2={expected_2g}", text)

            with self.assertRaises(ValueError):
                bigram(sentences, arpa, discount=0.0)

    def test_repack_graph_loads_and_recognizes_via_ruasr2_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Строим компактную monophone-tdnnf модель и переупаковываем её под новый текст.
            base_sents = [["привет", "мир"], ["дом", "вода"]]
            phones, lex = lexicon(base_sents)
            net = Network({"width": 16, "rank": 4, "strides": [1]}, len(phones), seed=7)
            src_model_dir = root / "src_mono"
            export(
                src_model_dir,
                net,
                phones,
                lex,
                base_sents,
                {"beam": 10.0, "max_active": 500, "lm_scale": 1.0, "word_cost": 0.0},
            )
            validate(src_model_dir, full=True)

            lm_txt = root / "new_lm.txt"
            lm_txt.write_text(
                "привет мир\nпривет мир\nдом мир\nмир дом\nвода дом\n",
                encoding="utf8",
            )
            dst_model_dir = root / "repacked_mono"
            stats = repack_graph(
                src_model_dir,
                dst_model_dir,
                lm_txt,
                max_vocab=100,
                min_bigram_count=2,
            )
            self.assertEqual(stats["family"], "monophone-tdnnf")
            self.assertEqual(stats["words"], 4)

            model = Model(dst_model_dir)
            try:
                stream = Stream(model, endpoint=True)
                pcm = _synthetic_speech(1.2)
                finals = stream.accept(pcm.tobytes())
                tail = stream.flush()
                self.assertIsInstance(finals, list)
                self.assertIsInstance(tail, str)
            finally:
                _release_model(model)

            # Проверяем также tune_decoder с переупаковкой на синтетическом dev-каталоге.
            dev_dir = root / "dev_syn"
            dev_dir.mkdir()
            sf.write(dev_dir / "u1.wav", _synthetic_speech(1.0), 16000, subtype="PCM_16")
            (dev_dir / "wav.scp").write_text("u1 u1.wav\n", encoding="utf8")
            (dev_dir / "text").write_text("u1 привет мир\n", encoding="utf8")

            report = tune_decoder(
                dst_model_dir,
                [dev_dir],
                lm_scales=[0.8, 1.2],
                word_costs=[0.0, 0.5],
                beams=[10.0],
                silences=[1.0],
                lm_text=lm_txt,
                min_bigram_count=2,
                apply_best=True,
                out_report=root / "tune_report.json",
            )
            self.assertTrue(report["applied"])
            self.assertTrue(report["used_repack"])
            self.assertEqual(len(report["trials"]), 4)
            validate(dst_model_dir, full=True)


class TestCorpusLMAndTreeOffline(unittest.TestCase):
    def test_audio_corpus_filters_resume_and_zero_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_dev = _synthetic_speech(1.4, freq_hz=260.0)
            p_dup_text = _synthetic_speech(1.4, freq_hz=330.0)
            p_train = _synthetic_speech(1.5, freq_hz=410.0)

            # Проверка фильтров качества: цифры, тишина, клиппинг, короткая длительность.
            self.assertFalse(filter_utterance(p_dev, "привет 123")[0])
            self.assertFalse(filter_utterance(p_dev, "hello мир")[0])
            self.assertFalse(filter_utterance(np.zeros(24000, dtype="<i2"), "привет мир")[0])
            self.assertFalse(filter_utterance(p_dev[:1600], "привет")[0])
            clipped = np.full(24000, 32767, dtype="<i2")
            self.assertFalse(filter_utterance(clipped, "привет мир")[0])

            builder = CorpusBuilder(root / "corp", resume=False)
            with builder.manifest_path.open("a", encoding="utf8") as mfp:
                self.assertTrue(builder.try_add("dev_sova", "sova", p_dev, "привет мир", mfp))
                # Утечка текста из dev в train и дубликат аудио блокируются.
                self.assertFalse(builder.try_add("train", "sova", p_dup_text, "привет мир", mfp))
                self.assertFalse(builder.try_add("train", "sova", p_dev, "другой текст", mfp))
                self.assertTrue(builder.try_add("train", "sova", p_train, "молоко и берёза", mfp))

            # Возобновление --resume восстанавливает dev_texts и train_texts (двусторонняя защита).
            builder2 = CorpusBuilder(root / "corp", resume=True)
            with builder2.manifest_path.open("a", encoding="utf8") as mfp:
                self.assertFalse(
                    builder2.try_add("dev_ruls", "ruls", _synthetic_speech(1.5, 500.0), "молоко и берёза", mfp)
                )

            summary = export_kaldi_splits(root / "corp", builder2.records, rejects=builder2.rejects)
            self.assertEqual(summary["total_utterances"], 2)
            train_items = list(read_dataset(root / "corp" / "train"))
            self.assertEqual(len(train_items), 1)
            self.assertEqual(train_items[0][1], "молоко и берёза")

            # Сборка LM и словаря оффлайн (--no-download) со словарём ударений.
            stress_file = root / "stress.txt"
            stress_file.write_text("молоко молок+о\nвода 1\n", encoding="utf8")
            stress_map = parse_stress_dict(stress_file)
            self.assertEqual(stress_map, {"молоко": 2, "вода": 1})

            extra = root / "extra.txt"
            extra.write_text("молоко и вода\nвода и молоко\n", encoding="utf8")
            lm_out = root / "lm"
            lm_args = parse_lm_args(
                [
                    "--train-kaldi-text",
                    str(root / "corp" / "train" / "text"),
                    "--extra-text",
                    str(extra),
                    "--stress-dict",
                    str(stress_file),
                    "--out-dir",
                    str(lm_out),
                    "--no-download",
                    "--min-bigram-count",
                    "2",
                ]
            )
            lm_summary = build_lm_and_lexicon(lm_args)
            self.assertGreaterEqual(lm_summary["vocab_size"], 4)
            lex_text = (lm_out / "lexicon_variants.txt").read_text(encoding="utf8")
            self.assertIn("молоко m a l a k o", lex_text)
            self.assertTrue((lm_out / "lm.arpa").is_file())

    def test_augmenter_specaugment_and_tree_stats(self) -> None:
        aug = AudioAugmenter(seed=11)
        pcm = _synthetic_speech(1.2)
        w1 = aug.augment_waveform(pcm, rng=np.random.default_rng(77))
        w2 = aug.augment_waveform(pcm, rng=np.random.default_rng(77))
        np.testing.assert_array_equal(w1, w2)
        self.assertEqual(w1.dtype, np.float32)

        # SpecAugment с lengths не трогает область паддинга и реально маскирует валидную часть.
        rng_sa = np.random.default_rng(19)
        feats = rng_sa.normal(2.0, 1.0, (2, 40, 40)).astype(np.float32)
        feats[0, 20:, :] = 0.0
        aug_feats = apply_spec_augment(feats, lengths=[20, 40], rng=np.random.default_rng(3))
        np.testing.assert_array_equal(aug_feats[0, 20:, :], 0.0)
        self.assertFalse(np.array_equal(aug_feats[0, :20, :], feats[0, :20, :]))
        self.assertFalse(np.any(aug_feats[0, :20, :] == 0.0))

        # Проверка трифонных статистик, вычитания (align_clean) и построения tree.json.
        self.assertEqual(parse_stages("mono,align_clean"), ["mono", "align_clean"])
        self.assertGreaterEqual(len(RUSSIAN_PHONE_GROUPS), 12)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "phones.json").write_text(
                json.dumps({"phones": ["sil", "a", "o", "b", "bj"]}), encoding="utf8"
            )
            g = transcript(["а"], {"а": [[1]]}, 5)
            rng = np.random.default_rng(5)
            f_keep = rng.normal(0.0, 1.0, (12, 40))
            f_drop = rng.normal(3.0, 1.0, (12, 40))
            stats: dict = {}
            accumulate_alignment(stats, g, np.ones(12, dtype=np.int32), f_keep)
            accumulate_alignment(stats, g, np.ones(12, dtype=np.int32), f_drop)
            _subtract_alignment_stats(stats, g, np.ones(12, dtype=np.int32), f_drop)
            self.assertEqual(stats[(-1, 1, -1)].count, 12)
            np.testing.assert_allclose(stats[(-1, 1, -1)].total, f_keep.sum(axis=0), atol=1e-10)

            stats[(-1, 0, -1)] = Stats.from_frames(rng.normal(0.0, 1.0, (12, 40)))
            stats[(3, 1, -1)] = Stats.from_frames(rng.normal(5.0, 1.0, (12, 40)))
            save_triphone_stats(td / "triphone_stats.npz", stats)
            loaded = load_triphone_stats(td / "triphone_stats.npz")
            self.assertEqual(set(loaded.keys()), set(stats.keys()))

            tree_path = stage_tree({"tree": {"max_pdfs": 10, "min_frames": 5}}, td, td, resume=False)
            tree = json.loads(tree_path.read_text(encoding="utf8"))
            self.assertGreaterEqual(tree["pdf_count"], 6)

    def test_fb_nogil_matches_reference(self) -> None:
        rng = np.random.default_rng(99)
        g = phone_loop(6)
        scores = rng.normal(size=(18, 6))
        from ruasr2.objective import forward_backward

        z_ref, p_ref = forward_backward(scores, g)
        z_ng, p_ng = _fb_nogil(scores, g.pdf, g.src, g.dst, g.weights, g.initial, g.final)
        self.assertAlmostEqual(z_ref, z_ng, places=12)
        np.testing.assert_allclose(p_ref, p_ng, atol=1e-12)


@unittest.skipIf(torch is None, "PyTorch не установлен в текущем окружении (.venv без CUDA)")
class TestTorchNumericalParity(unittest.TestCase):
    def test_torch_povey_mfcc_parity(self) -> None:
        from training.torch_tdnnf import TorchPoveyMFCC

        pcm = _synthetic_speech(1.5, freq_hz=310.0)
        ref = MFCC()(pcm.astype("f"))
        torch_mfcc = TorchPoveyMFCC()
        actual = torch_mfcc(torch.from_numpy(pcm)).detach().cpu().numpy()
        self.assertEqual(actual.shape, ref.shape)
        max_abs = float(np.max(np.abs(actual - ref)))
        self.assertLess(max_abs, 1e-4, f"MFCC max_abs={max_abs}")

        # Проверка батчевого входа (B=2) и CUDA (если доступна)
        batch = torch.stack([torch.from_numpy(pcm), torch.from_numpy(pcm)], dim=0)
        actual_b = torch_mfcc(batch).detach().cpu().numpy()
        self.assertLess(float(np.max(np.abs(actual_b[0] - ref))), 1e-4)
        self.assertLess(float(np.max(np.abs(actual_b[1] - ref))), 1e-4)
        if torch.cuda.is_available():
            gpu_mfcc = TorchPoveyMFCC().cuda()
            actual_gpu = gpu_mfcc(torch.from_numpy(pcm).cuda()).detach().cpu().numpy()
            self.assertLess(float(np.max(np.abs(actual_gpu - ref))), 1e-4)

    def test_chain_tdnnf_export_parity_and_stream(self) -> None:
        from training.compile_bundle import compile_bundle
        from training.torch_tdnnf import ChainTdnnfNet, TorchPoveyMFCC
        from training.train_pipeline import save_checkpoint_atomic

        torch.manual_seed(42)
        phones = ["sil", "a", "b", "d", "m", "o", "p", "r", "v", "i", "t"]
        # Тестируем оба профиля: mono и компактный аналог large с prefinal.
        for prof_spec in (
            PROFILES["mono"],
            resolve_profile(
                {
                    "profile": "large_mini",
                    "width": 64,
                    "rank": 16,
                    "bypass_scale": 0.75,
                    "prefinal_dim": 32,
                }
            ),
        ):
            net = ChainTdnnfNet(len(phones), profile=prof_spec)
            # Сдвигаем running stats BN от дефолтных (0, 1), чтобы реально проверить их экспорт.
            with torch.no_grad():
                for i, bn in enumerate(net.bn_modules()):
                    bn.running_mean.fill_(0.15 * (i + 1))
                    bn.running_var.fill_(0.8 + 0.1 * (i + 1))
            net.eval()

            pcm = _synthetic_speech(1.3, freq_hz=280.0)
            mfcc = TorchPoveyMFCC()
            with torch.no_grad():
                torch_scores = net(mfcc(torch.from_numpy(pcm))).cpu().numpy()

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ckpt_path = root / "model.pt"
                save_checkpoint_atomic(
                    ckpt_path,
                    {
                        "stage": "mono",
                        "profile": net.profile.to_dict(),
                        "num_pdfs": len(phones),
                        "phones": phones,
                        "model_state": net.state_dict(),
                    },
                )
                lm_txt = root / "lm_corpus.txt"
                lm_txt.write_text("дом папа\nдом папа\nмама дом\n", encoding="utf8")
                out_bundle = root / "bundle"
                compile_bundle(
                    checkpoint_path=ckpt_path,
                    out_dir=out_bundle,
                    lm_text_path=lm_txt,
                    min_bigram_count=1,
                )
                # Убеждаемся, что output_xent не попал в weights.npz
                with np.load(out_bundle / "weights.npz") as w:
                    self.assertFalse(any("xent" in k for k in w.files))

                model = Model(out_bundle)
                try:
                    ru_scores = model.acoustic_scores(pcm)
                    self.assertEqual(ru_scores.shape, torch_scores.shape)
                    max_abs = float(np.max(np.abs(ru_scores - torch_scores)))
                    self.assertLess(max_abs, 1e-4, f"Export parity max_abs={max_abs} for {prof_spec.name}")

                    # Проверяем потоковый инференс через Stream чанками.
                    stream = Stream(model, endpoint=True)
                    raw = pcm.tobytes()
                    for off in range(0, len(raw), 3200):
                        finals = stream.accept(raw[off : off + 3200])
                        self.assertIsInstance(finals, list)
                    self.assertIsInstance(stream.partial(), str)
                    self.assertIsInstance(stream.flush(), str)
                finally:
                    _release_model(model)

    def test_torch_lfmmi_value_and_gradient_parity(self) -> None:
        from training.torch_lfmmi import (
            ChainLFMMICriterion,
            DenominatorGraphTorch,
            torch_lfmmi_loss,
        )

        lex = {"а": [[1, 2]], "б": [[2, 1]]}
        tree = {
            "roots": [
                {"pdf": 0},
                {"side": 0, "group": [-1], "yes": {"pdf": 1}, "no": {"pdf": 3}},
                {"pdf": 2},
            ],
            "pdf_count": 4,
        }
        num1 = transcript(["а", "б"], lex, 3, tree=tree)
        num2 = transcript(["б", "а"], lex, 3, tree=tree)
        den = context_loop(lex, 3, tree)

        rng = np.random.default_rng(123)
        sc1 = rng.normal(0.0, 1.5, size=(12, 4)).astype(np.float64)
        sc2 = rng.normal(0.0, 1.5, size=(8, 4)).astype(np.float64)

        loss1_ref, grad1_ref = lf_mmi(sc1, num1, den)
        loss2_ref, grad2_ref = lf_mmi(sc2, num2, den)
        loss_ref = 0.5 * (loss1_ref + loss2_ref)

        # Батч с разными длинами [12, 8]
        padded = np.zeros((2, 12, 4), dtype=np.float64)
        padded[0, :12] = sc1
        padded[1, :8] = sc2
        scores_t = torch.tensor(padded, dtype=torch.float64, requires_grad=True)
        lengths_t = torch.tensor([12, 8], dtype=torch.long)

        den_torch = DenominatorGraphTorch(den, compute_dtype=torch.float64)
        loss_t = torch_lfmmi_loss(scores_t, lengths_t, [num1, num2], den_torch)
        loss_t.backward()

        self.assertLess(abs(float(loss_t.item()) - loss_ref), 1e-5)
        grad_t = scores_t.grad.detach().cpu().numpy()
        self.assertLess(float(np.max(np.abs(grad_t[0, :12] - 0.5 * grad1_ref))), 1e-5)
        self.assertLess(float(np.max(np.abs(grad_t[1, :8] - 0.5 * grad2_ref))), 1e-5)
        # За пределами lengths градиент строго нулевой
        np.testing.assert_array_equal(grad_t[1, 8:], 0.0)

        # Проверка полного ChainLFMMICriterion с xent-головой и L2 (в т.ч. на CUDA, если доступна)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        scores_f = torch.tensor(padded, dtype=torch.float32, device=dev, requires_grad=True)
        xent_f = torch.tensor(padded * 0.5, dtype=torch.float32, device=dev, requires_grad=True)
        with ChainLFMMICriterion(den, xent_weight=0.1, l2_regularize=5e-5, num_workers=2).to(dev) as crit:
            total, metrics = crit(scores_f, lengths_t.to(dev), [num1, num2], xent_scores=xent_f)
            total.backward()
        self.assertTrue(np.isfinite(metrics["total"]))
        self.assertIn("xent", metrics)
        self.assertIsNotNone(scores_f.grad)
        self.assertIsNotNone(xent_f.grad)


if __name__ == "__main__":
    unittest.main()
