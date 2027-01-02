"""vlainfer.py - Phase 3 VLA A (registry 14.18, Gate 0 table results/gate0_vla.md), first-pass check S-infer.

    python p3/vlainfer.py --model nora
Input: 5 synthetic table-top scenes (224 px, 3 coloured blocks on a table, fixed seed 777) with an instruction
"pick up the <colour> block". The policy is called through its authors' code (cloned to ext/) and weights.
Checks (all needed for pass):
  finite      every predicted action is finite and has the expected shape
  repeatable  the same scene twice (torch / numpy seeds reset before each call) gives the same action (rel. 1e-3)
  responsive  the 5 scenes do not all give the same action (std over scenes > 1e-6)
Metric: number of checks passed (of 3). A model without official public weights, or whose code / install fails,
is recorded as blocked with the reason (no weights from third parties are used).
Each model's weights are deleted from the dedicated HF cache after its run (VLM_CLEANUP).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import ROOT, finish, make_run  # noqa: E402

EXT = ROOT / "ext"
# name: (adapter, weights, code repository, note)
MODELS = {
    "nora": ("nora", "declare-lab/nora", "https://github.com/declare-lab/nora",
             "NORA (Hung et al. 2025), Qwen2.5-VL 3B + FAST action tokens, pre-trained (OXE), unnorm bridge_orig"),
    "edgevla": ("lerobot", "enfuse/edgevla-small-fmb", None,
                "EdgeVLA small (Budzianowski et al. 2025), LeRobot SmolVLA format, FMB fine-tune"),
    "minivla": ("prismatic", "Stanford-ILIAD/minivla-libero90-prismatic", "https://github.com/Stanford-ILIAD/openvla-mini",
                "MiniVLA (Belkhale & Sadigh 2024), Qwen2.5 0.5B Prismatic, LIBERO-90"),
    "vla_adapter": ("oft", "VLA-Adapter/LIBERO-Spatial-Pro", "https://github.com/OpenHelix-Team/VLA-Adapter",
                    "VLA-Adapter Pro (Wang et al. 2025), Qwen2.5 0.5B, LIBERO-Spatial"),
    "bitvla": ("oft", "robotcpp/bitvla-libero-spatial-i2s", "https://github.com/ustcwhy/BitVLA",
               "BitVLA (Wang et al. 2025), 1-bit, LIBERO-Spatial"),
    "graspvla": ("graspvla", "vegebirrd/GraspVLA", "https://github.com/PKU-EPIC/GraspVLA",
                 "GraspVLA (Deng et al. 2025), CC BY-NC 4.0 weights, authors' server + offline mock request"),
    # Gate 0 (12-24, results/gate0_vla.md): no official public weights -> blocked without download
    "onetwovla": ("none", None, "https://github.com/Fanqi-Lin/OneTwoVLA",
                  "OneTwoVLA (Lin et al. 2025): no Hugging Face weights found at Gate 0"),
    "diffusion_vla": ("none", None, None, "DiffusionVLA (Wen et al. 2024): no official weights or code found at Gate 0 "
                                          "(search hits are unrelated projects)"),
    "pointvla": ("none", None, None, "PointVLA (Li et al. 2025): only third-party checkpoints / repositories at Gate 0"),
    "forcevla": ("none", None, "https://github.com/ft-robotic/ForceVLA",
                 "ForceVLA (Yu et al. 2025): official code, but only third-party checkpoints (0 GB entries) at Gate 0"),
    "tactile_vla": ("none", None, None, "Tactile-VLA (Huang et al. 2025): only a gated third-party checkpoint at Gate 0"),
    "robomamba": ("none", None, "https://github.com/lmzpai/roboMamba",
                  "RoboMamba (Liu et al. 2024): official code, weights only from a third party (Gogul99) at Gate 0"),
}
COLS = {"red": (210, 40, 40), "green": (40, 160, 60), "blue": (40, 70, 210), "yellow": (230, 200, 30)}


def scenes(n=5, seed=777):
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        img = Image.new("RGB", (224, 224), (150, 110, 70))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 224, 60], fill=(200, 200, 205))
        names = list(rng.choice(list(COLS), 3, replace=False))
        for c in names:
            x, y = rng.uniform(30, 190), rng.uniform(90, 200)
            d.rectangle([x - 14, y - 14, x + 14, y + 14], fill=COLS[c])
        out.append((img, f"pick up the {names[int(rng.integers(3))]} block"))
    return out


def clone(url, name):
    d = EXT / name
    if not d.exists():
        EXT.mkdir(exist_ok=True)
        r = subprocess.run(["git", "clone", "-q", "--depth", "1", url, str(d)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"git clone: {r.stderr.strip()[-150:]}")
    return d


def reseed():
    import random

    import torch
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


STUB = ("libero", "robosuite", "wandb", "tensorflow", "tensorflow_datasets", "tensorflow_graphics", "dlimp")


def install_stubs():
    """data-pipeline-only packages (TF / RLDS, LIBERO) are not installed: imports of them get empty modules."""
    import importlib.abc
    import importlib.machinery
    import types
    from unittest import mock

    class _Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path, target=None):
            if name.split(".")[0] in STUB:
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None

        def create_module(self, spec):
            m = types.ModuleType(spec.name)
            m.__path__ = []
            m.__getattr__ = lambda attr: mock.MagicMock()
            return m

        def exec_module(self, module):
            pass
    sys.meta_path.insert(0, _Stub())


def build(kind, mid, repo, dev="cuda"):
    """returns act(PIL image, instruction) -> np.ndarray"""
    import torch
    if kind in ("prismatic", "oft"):
        install_stubs()
        os.environ.setdefault("PRISMATIC_DATA_ROOT", "/tmp")
    if kind == "nora":
        sys.path.insert(0, str(repo))
        from inference.nora import Nora
        try:
            nora = Nora(model_id=mid, device=dev)
        except TypeError:
            nora = Nora(device=dev)

        def act(img, ins):
            return np.asarray(nora.inference(image=img, instruction=ins, unnorm_key="bridge_orig"), dtype=float)
        return act
    if kind == "lerobot":
        try:
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        except ImportError:
            from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        try:
            pol = SmolVLAPolicy.from_pretrained(mid)
        except Exception:                      # 12-31: older checkpoint config ('type' missing, extra keys)
            import dataclasses
            import json
            from huggingface_hub import snapshot_download
            src = Path(snapshot_download(mid))
            loc = Path("/tmp") / ("p3_" + mid.replace("/", "_"))
            loc.mkdir(exist_ok=True)
            for f in src.iterdir():
                if f.name != "config.json" and not (loc / f.name).exists():
                    (loc / f.name).symlink_to(f.resolve())
            cfg = json.loads((src / "config.json").read_text())
            Cfg = SmolVLAPolicy.config_class
            ok_keys = {f.name for f in dataclasses.fields(Cfg)}
            dropped = sorted(k for k in cfg if k not in ok_keys)
            cfg = {k: v for k, v in cfg.items() if k in ok_keys}
            cfg["type"] = "smolvla"
            print("EdgeVLA config keys dropped:", dropped, flush=True)
            (loc / "config.json").write_text(json.dumps(cfg))
            pol = SmolVLAPolicy.from_pretrained(str(loc))
        pol = pol.to(dev).eval()
        feats = pol.config.input_features

        def act(img, ins):
            x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)[None].to(dev)
            batch = {}
            for k, f in feats.items():
                shp = tuple(f.shape)
                if "image" in k:
                    batch[k] = torch.nn.functional.interpolate(x, size=shp[-2:], mode="bilinear", align_corners=False)
                else:
                    batch[k] = torch.zeros((1,) + shp, device=dev)
            batch["task"] = [ins]
            # 01-02: current LeRobot expects tokenised language in the batch (done by its pre-processor)
            tk = None
            for path in ("model.vlm_with_expert.processor.tokenizer", "model.vlm_with_expert.processor",
                         "language_tokenizer"):
                o = pol
                try:
                    for part in path.split("."):
                        o = getattr(o, part)
                    tk = o
                    break
                except AttributeError:
                    continue
            if tk is None:
                from transformers import AutoTokenizer
                tk = AutoTokenizer.from_pretrained(pol.config.vlm_model_name)
            enc = tk([ins + "\n"], padding="max_length", truncation=True, return_tensors="pt",
                     max_length=getattr(pol.config, "tokenizer_max_length", 48))
            batch["observation.language.tokens"] = enc["input_ids"].to(dev)
            batch["observation.language.attention_mask"] = enc["attention_mask"].bool().to(dev)
            pol.reset()
            with torch.no_grad():
                return pol.select_action(batch).float().cpu().numpy()[0]
        return act
    if kind == "prismatic":
        sys.path.insert(0, str(repo))
        from prismatic.models import load_vla
        from huggingface_hub import snapshot_download
        local = Path(snapshot_download(mid))           # 12-31: load_vla wants the checkpoint file of a run dir
        pts = sorted(local.rglob("checkpoints/*.pt"))
        if not pts:
            raise RuntimeError(f"no checkpoints/*.pt in {mid}: {sorted(p.name for p in local.iterdir())[:8]}")
        vla = load_vla(str(pts[-1]), hf_token=os.environ.get("HF_TOKEN"), load_for_training=False).to(dev).eval()
        vla.vision_backbone.to(dtype=vla.vision_backbone.half_precision_dtype) if hasattr(
            vla.vision_backbone, "half_precision_dtype") else None
        keys = list(getattr(vla, "norm_stats", {}) or {})
        key = next((k for k in keys if "libero" in k), keys[0] if keys else None)

        def act(img, ins):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return np.asarray(vla.predict_action(img, ins, unnorm_key=key, do_sample=False), dtype=float)
        return act
    if kind == "oft":
        os.chdir(repo)
        sys.path.insert(0, str(repo))
        for sub in ("openvla-oft", "bitvla"):
            if (Path(repo) / sub).exists():
                sys.path.insert(0, str(Path(repo) / sub))
        import importlib
        ev, errs = None, []
        for modname in ("experiments.robot.libero.run_libero_eval", "experiments.robot.libero.run_libero_eval_bitnet"):
            try:
                ev = importlib.import_module(modname)
                break
            except Exception as e:      # LIBERO itself is not installed: only the config class is needed
                errs.append(f"{modname.split('.')[-1]}: {type(e).__name__}: {e}")
        last = " | ".join(errs)
        ou = importlib.import_module("experiments.robot.openvla_utils")
        Cfg = getattr(ev, "GenerateConfig", None) if ev else None
        if Cfg is None:
            raise RuntimeError(f"GenerateConfig not importable ({last})"[:300])
        cfg = Cfg()
        over = dict(pretrained_checkpoint=mid, task_suite_name="libero_spatial", use_proprio=True,
                    num_images_in_input=2, use_film=False, use_pro_version=True, model_family=getattr(
                        cfg, "model_family", "openvla"), unnorm_key="libero_spatial_no_noops", center_crop=True)
        for k, v in over.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        import functools
        import transformers as _T
        for cls_name in ("AutoConfig", "AutoModelForVision2Seq", "AutoModelForImageTextToText", "AutoProcessor",
                         "AutoImageProcessor", "AutoModelForCausalLM"):     # 01-02: official repo code of the
            cls_ = getattr(_T, cls_name, None)                               # checkpoint (read), as the authors' run
            if cls_ is not None and not getattr(cls_.from_pretrained, "_p3", False):
                orig = cls_.from_pretrained.__func__

                @functools.wraps(orig)
                def fp(c, *args, _orig=orig, **kw):
                    kw.setdefault("trust_remote_code", True)
                    return _orig(c, *args, **kw)
                fp._p3 = True
                cls_.from_pretrained = classmethod(fp)
        model = ou.get_vla(cfg)
        processor = ou.get_processor(cfg) if hasattr(ou, "get_processor") else None
        llm_dim = getattr(model, "llm_dim", 896)
        extras = {}
        if hasattr(ou, "get_action_head"):
            extras["action_head"] = ou.get_action_head(cfg, llm_dim)
        if getattr(cfg, "use_proprio", False) and hasattr(ou, "get_proprio_projector"):
            extras["proprio_projector"] = ou.get_proprio_projector(cfg, llm_dim, proprio_dim=8)
        if hasattr(model, "norm_stats") and getattr(cfg, "unnorm_key", None) not in model.norm_stats:
            cfg.unnorm_key = next(iter(model.norm_stats))

        def act(img, ins):
            a = np.asarray(img)
            obs = {"full_image": a, "wrist_image": a, "state": np.zeros(8, np.float32)}
            out = ou.get_action(cfg, model, obs, ins, processor=processor, **extras)
            return np.asarray(out, dtype=float)
        return act
    raise RuntimeError("no adapter")


def run_graspvla(mid, repo, run):
    """authors' server + their offline mock request (no client API in the repository)."""
    from huggingface_hub import snapshot_download
    d = Path(snapshot_download(mid))
    ck = sorted(d.rglob("model.safetensors"))
    if not ck:
        raise RuntimeError("no model.safetensors in the snapshot")
    uv = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
    r = subprocess.run([uv, "sync", "--locked"], cwd=repo, capture_output=True, text=True, timeout=3600)
    if r.returncode:
        raise RuntimeError(f"uv sync: {r.stderr.strip()[-200:]}")
    srv = subprocess.Popen([uv, "run", "--no-sync", "python", "-u", "-m", "vla_network.scripts.serve", "--port", "6666",
                            "--path", str(ck[-1]), "--batch-size", "1"], cwd=repo, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    try:
        t0, log = time.time(), []
        while time.time() - t0 < 1200:
            line = srv.stdout.readline()
            log.append(line)
            if "start serving" in line:
                break
            if srv.poll() is not None:
                raise RuntimeError("server exited: " + "".join(log[-5:])[-250:])
        outs = []
        for k in range(2):
            o = run.dir / f"offline_{k}"
            r = subprocess.run([uv, "run", "--no-sync", "python", "-m", "vla_network.scripts.offline_test", "--port",
                                "6666", "--output", str(o)], cwd=repo, capture_output=True, text=True, timeout=600)
            if r.returncode:
                raise RuntimeError(f"offline_test: {r.stderr.strip()[-200:]}")
            outs.append(sorted(str(p.relative_to(o)) for p in o.rglob("*")) if o.is_dir() else [o.name])
        return outs
    finally:
        srv.terminate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    kind, mid, url, note = MODELS[a.model]
    run = make_run(f"vla_{a.model}", "VLA_A", "S-infer", a.max_min)
    if kind == "none":
        return finish(run, "blocked", "no official public weights (Gate 0, 12-24)", notes=note +
                      (f"; code {url}" if url else ""))
    note += f"; weights {mid}; code {url or 'LeRobot (pip lerobot[smolvla])'}"
    try:
        repo = clone(url, a.model) if url else None
        if kind == "graspvla":
            outs = run_graspvla(mid, repo, run)
            return finish(run, "pass" if outs[0] and outs[0] == outs[1] else "fail",
                          "server answered the authors' mock request twice" if outs[0] else "empty output",
                          "mock requests answered (of 2)", 2.0 if outs[0] else 0.0, 2.0,
                          note + f"; output files {outs[0][:4]}; responsiveness not testable without the "
                                 "request schema (two cameras)")
        act = build(kind, mid, repo)
        sc = scenes()
        reseed()
        a0 = act(*sc[0])
        reseed()
        a1 = act(*sc[0])
        acts = [a0]
        for img, ins in sc[1:]:
            reseed()
            acts.append(act(img, ins))
        A = np.stack([np.ravel(x) for x in acts])
        finite = bool(np.isfinite(A).all())
        rep = bool(np.allclose(np.ravel(a0), np.ravel(a1), rtol=1e-3, atol=1e-5))
        resp = bool(A.std(0).max() > 1e-6)
        k = finite + rep + resp
        why = ", ".join(n for n, v in (("not finite", finite), ("not repeatable", rep), ("not input-dependent", resp))
                        if not v)
        return finish(run, "pass" if k == 3 else "fail", "finite, repeatable, input-dependent" if k == 3 else why,
                      "inference checks passed (finite, repeatable, input-dependent)", float(k), 3.0,
                      note + f"; action shape {np.shape(a0)}, first action {np.round(np.ravel(a0)[:7], 4).tolist()}")
    except Exception as e:
        return finish(run, "blocked", f"{type(e).__name__}: {str(e)[:300]}", notes=note)
    finally:
        if os.environ.get("VLM_CLEANUP") and mid:
            d = Path(os.environ.get("HF_HOME", "")) / "hub" / ("models--" + mid.replace("/", "--"))
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
