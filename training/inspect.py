from pathlib import Path

from ruasr2 import Model
from ruasr2.kaldi import read_network


def inspect(root):
    root = Path(root)
    bundle = root / "model" if (root / "model").is_dir() else root
    result = dict(
        inference_ready=False,
        lm_adaptation_ready=False,
        graph_rebuild_ready=False,
        acoustic_finetune_ready=False,
        transfer_learning_ready=False,
        missing_artifacts=[],
        compatibility_errors=[],
    )
    try:
        model = Model(bundle)
        result["inference_ready"] = True
        result["lm_adaptation_ready"] = getattr(model, "lm", None) is not None
        result["pdfs"] = model.manifest["pdfs"]
    except (ValueError, KeyError, OSError, IndexError, TypeError) as exc:
        result["inference_error"] = str(exc)
    files = [
        "exp/net/final.mdl",
        "exp/tree/tree",
        "data/lang/phones.txt",
        "conf/hi.conf",
    ]
    am = root / files[0]
    if not am.is_file():
        am = bundle / "am/final.mdl"
    if am.is_file():
        try:
            pdf, _, nodes, comps, _, _ = read_network(am)
            v = nodes.get("ivector", {}).get("dim", 0)
            result.update(
                ivector=v, mfcc=nodes["input"]["dim"], pdfs=int(pdf.max()) + 1
            )
            if "output-xent" not in nodes:
                result["compatibility_errors"].append(
                    "missing output-xent for Chain transfer"
                )
            if v:
                files.extend(
                    "exp/extractor/" + name
                    for name in (
                        "final.ie",
                        "final.mat",
                        "final.dubm",
                        "splice_opts",
                        "global_cmvn.stats",
                        "online_cmvn.conf",
                    )
                )
            output = nodes[nodes["output"]["desc"]]["component"]
            if (
                comps[output]["W"].shape[0] != result["pdfs"]
                or nodes["input"]["dim"] != 40
            ):
                result["compatibility_errors"].append(
                    "incompatible PDF or feature count"
                )
        except (ValueError, KeyError, OSError, IndexError, TypeError) as exc:
            result["compatibility_errors"].append(str(exc))
    result["missing_artifacts"] = [
        f for f in files if not (root / f).is_file() or not (root / f).stat().st_size
    ]
    result["graph_rebuild_ready"] = all(
        (root / f).is_file()
        for f in (
            "exp/net/final.mdl",
            "exp/net/tree",
            "data/chain/L_disambig.fst",
            "data/chain/G.fst",
            "data/chain/phones.txt",
            "data/chain/words.txt",
        )
    )
    result["transfer_learning_ready"] = (
        not result["missing_artifacts"] and not result["compatibility_errors"]
    )
    result["acoustic_finetune_ready"] = (
        result["transfer_learning_ready"] and (root / "exp/sat/final.mdl").is_file()
    )
    return result
