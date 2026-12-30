"""Runs in SpeciesNet's own Python environment (scripts/get_speciesnet.sh), never in Birdbrain's: started by
birdbrain/night_names.py as `python -I speciesnet_worker.py COUNTRY STATE`. Reads one photo path per line on stdin and
answers each with one JSON line on stdout: {"detections": [{"conf", "class", "score"}]} or {"error": "..."}. The first
line out is {"ready": true}, once the models are loaded. Imports nothing from Birdbrain."""
import json
import os
import sys


def main() -> None:
    out = os.fdopen(os.dup(1), "w")  # the answers' own stream: anything a library prints goes to stderr instead
    os.dup2(2, 1)
    country, state = (sys.argv[1:] + ["", ""])[:2]

    import torch

    torch.set_num_threads(2)  # measured on a Pi 5: 4 are no faster, and the camera needs the rest
    from speciesnet import DEFAULT_MODEL, SpeciesNet

    model = SpeciesNet(DEFAULT_MODEL)

    def say(answer: dict) -> None:
        out.write(json.dumps(answer) + "\n")
        out.flush()

    say({"ready": True})
    for line in sys.stdin:
        try:
            p = model.predict(filepaths=[line.rstrip("\n")], country=country or None, admin1_region=state or None,
                              run_mode="single_thread")["predictions"][0]
            if p.get("failures"):
                say({"error": "failed: " + ", ".join(p["failures"])})
                continue
            say({"detections": [
                {"conf": d["conf"], "class": d["processed_classification"]["class"],
                 "score": d["processed_classification"]["score"]}
                for d in p.get("detections", []) if "processed_classification" in d]})
        except Exception as e:  # one bad photo must not end the night
            say({"error": type(e).__name__})


if __name__ == "__main__":
    main()
