"""Из корня отдельного рабочего дерева. Используются только доверенные локальные веса."""
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd()))
from training.torch_tdnnf import ChainTdnnfNet, TorchPoveyMFCC
from ruasr2.evaluate import audio, table

OUT = Path("runs/epoch2x2")
CE = "context_ce/context_ce_final.pt"


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    wavs = list(table(Path("data/corpus_hparam_5h/dev/wav.scp")).items())
    mfcc = TorchPoveyMFCC()
    feats, samples = [], []
    for i in range(0, len(wavs), 10):
        uid, path = wavs[i]
        x = mfcc(torch.tensor(audio(path).astype("f")))
        feats.append(x)
        samples.append(dict(index_zero_based=i, utterance=uid, mfcc_frames=len(x),
                            output_frames=(len(x) + 2) // 3))
    assert len(samples) == 42
    assert sum(s["output_frames"] for s in samples) == 5992
    save("sample.csv", samples)
    rows = []
    for k in "ABCD":
        run = OUT/k
        stages = {"CE": CE} if k in "AB" else {}
        stages.update(BN="context_bn_calib.pt", LF_MMI="context_final.pt")
        for stage, filename in stages.items():
            ck = torch.load(run / filename, map_location="cpu", weights_only=False)
            model = ChainTdnnfNet(ck["num_pdfs"], profile=ck["profile"]).eval()
            model.load_state_dict(ck["model_state"])
            if stage == "BN":
                bn = {k: v for k, v in model.state_dict().items() if "running_" in k}
            if stage == "LF_MMI":
                assert bn and all(torch.equal(model.state_dict()[k], v) for k, v in bn.items())
            outputs = [model(x[:, :model.profile.num_ceps]) for x in feats]
            assert [len(y) for y in outputs] == [s["output_frames"] for s in samples]
            scores = torch.cat(outputs)
            assert torch.isfinite(scores).all()
            best = scores.argmax(1)
            rows.append(dict(model=run.name, stage=stage, pdfs=ck["num_pdfs"],
                             frames=len(best), distinct_argmax=best.unique().numel(),
                             sil_argmax_frames=int((best == 0).sum()),
                             sil_argmax_pct=round(100 * int((best == 0).sum()) / len(best), 4),
                             mean_max_softmax=round(scores.softmax(1).amax(1).mean().item(), 6),
                             mean_pdf_logit_std=round(scores.std(0).mean().item(), 6)))
    save("class_activity.csv", rows)


if __name__ == "__main__":
    main()
