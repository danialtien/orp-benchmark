"""Builders for third-party models cloned under ``third_party/``.

STATUS (2026-12-01). Written before the third-party code was available in this
workspace (GitHub is not reachable from the build machine), so each builder is
marked:

    build_rde        method names and fusion checked against RDE @ b3fd396;
                     gate not run yet. Follows the IRRA code base RDE is built on
                     (configs.yaml + best.pth, ``model.build.build_model``) and
                     RDE's inference rule (mean of BGE and TSE similarities).
                     Fails loudly if a method it expects is missing.
    build_tbps_clip  written against TBPS-CLIP @ ba090bc (eval path, transforms,
                     checkpoint format); gate not run yet.
    build_rasa       written against RaSa @ bd16aa1 (ITC + ITM top-k); needs
                     RaSa's environment (transformers 4.8.1); gate not run yet.

A builder is "verified" only when its model passes the clean-R@1 gate in
``configs/v2/models.yaml``. Until then its numbers do not go into a table.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List

import numpy as np

log = logging.getLogger(__name__)


def _l2(x):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def _isolated_import(repo_root: str | Path):
    """Put a third-party repo first on sys.path, dropping cached top-level
    packages with clashing names (IRRA, RDE and this repo all ship ``model``,
    ``datasets`` and ``utils``)."""
    root = Path(repo_root).resolve()
    if not root.is_dir():
        raise SystemExit(f"third-party repo not found: {root} (see third_party/README.md)")
    for name in ("model", "datasets", "utils", "solver", "processor"):
        for k in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[k]
    sys.path.insert(0, str(root))
    return root


# --------------------------------------------------------------------------- #
# RDE (Qin et al., CVPR 2024)                                                  #
# --------------------------------------------------------------------------- #
class RdeEncoder:
    """RDE as a dual encoder whose dot product is RDE's fused score.

    RDE's evaluator ranks by (S_BGE + S_TSE) / 2. With unit branch features,
    the concatenation [g_bge, g_tse] / sqrt(2) is itself a unit vector and

        q . g = (q_bge . g_bge + q_tse . g_tse) / 2 = (S_BGE + S_TSE) / 2,

    so ``encode_images`` / ``encode_texts`` return those concatenations
    (``fusion="mean"``) or one branch (``"bge"`` / ``"tse"``). Exposing features
    instead of only a similarity matrix is what lets the training-free remedies
    (DBA, alpha-QE, k-reciprocal) and flip TTA run on RDE; the ranking is
    unchanged up to float rounding (checked by ``fused_similarity``).
    """

    def __init__(self, repo_root, config, ckpt=None, device=None, batch=64,
                 fusion="mean"):
        import torch
        from sar_person.irra_encoder import (find_checkpoint, infer_num_classes,
                                             load_config, state_dict_of)
        _isolated_import(repo_root)
        from datasets.build import build_transforms        # RDE keeps IRRA's layout
        from model.build import build_model
        from utils.simple_tokenizer import SimpleTokenizer
        self.torch, self.batch, self.fusion = torch, batch, fusion
        self.cfg = load_config(config)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = find_checkpoint(config, ckpt)
        state = state_dict_of(torch.load(ck, map_location="cpu"))
        model = build_model(self.cfg, num_classes=infer_num_classes(state))
        missing, unexpected = model.load_state_dict(state, strict=False)
        if any(k.startswith("base_model.") for k in missing):
            raise SystemExit("RDE backbone did not load; check --config matches --ckpt")
        if missing or unexpected:
            log.warning("[rde] missing=%d unexpected=%d (first: %s)", len(missing),
                        len(unexpected), (list(missing) + list(unexpected))[:5])
        self.model = model.to(self.device).eval()
        need = ["encode_image", "encode_text", "encode_image_tse", "encode_text_tse"]
        absent = [m for m in need if not hasattr(self.model, m)]
        if absent:
            have = [m for m in dir(self.model) if m.startswith("encode")]
            raise SystemExit(f"[rde] model lacks {absent}; it has {have}. "
                             "Update RdeEncoder to the method names of this RDE revision.")
        self.transform = build_transforms(img_size=self.cfg.img_size, is_train=False)
        self.tok = SimpleTokenizer()
        self.text_length = int(self.cfg.get("text_length", 77))
        self.tag = f"rde:{Path(config).parent.name}"

    def _imgs(self, paths: List[str]):
        from PIL import Image
        t = self.torch
        for i in range(0, len(paths), self.batch):
            ims = []
            for p in paths[i:i + self.batch]:
                with Image.open(p) as im:
                    ims.append(self.transform(im.convert("RGB")))
            yield t.stack(ims).to(self.device)

    def _txts(self, texts: List[str]):
        from datasets.bases import tokenize
        t = self.torch
        for i in range(0, len(texts), self.batch):
            yield t.stack([tokenize(s, self.tok, text_length=self.text_length, truncate=True)
                           for s in texts[i:i + self.batch]]).to(self.device)

    def features(self, paths, texts):
        t, m = self.torch, self.model
        G, Gt, Q, Qt = [], [], [], []
        with t.no_grad():
            for x in self._imgs(paths):
                G.append(m.encode_image(x).float().cpu().numpy())
                Gt.append(m.encode_image_tse(x).float().cpu().numpy())
            for y in self._txts(texts):
                Q.append(m.encode_text(y).float().cpu().numpy())
                Qt.append(m.encode_text_tse(y).float().cpu().numpy())
        return (_l2(np.concatenate(G)), _l2(np.concatenate(Gt)),
                _l2(np.concatenate(Q)), _l2(np.concatenate(Qt)))

    def _fuse(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self.fusion == "bge":
            return a
        if self.fusion == "tse":
            return b
        return (np.concatenate([a, b], axis=1) / np.sqrt(2.0)).astype(np.float32)

    def encode_images(self, paths, batch: int | None = None):
        t, m = self.torch, self.model
        if batch:
            self.batch = batch
        G, Gt = [], []
        with t.no_grad():
            for x in self._imgs(list(paths)):
                G.append(m.encode_image(x).float().cpu().numpy())
                Gt.append(m.encode_image_tse(x).float().cpu().numpy())
        return self._fuse(_l2(np.concatenate(G)), _l2(np.concatenate(Gt)))

    def encode_texts(self, texts, batch: int | None = None):
        t, m = self.torch, self.model
        if batch:
            self.batch = batch
        Q, Qt = [], []
        with t.no_grad():
            for y in self._txts(list(texts)):
                Q.append(m.encode_text(y).float().cpu().numpy())
                Qt.append(m.encode_text_tse(y).float().cpu().numpy())
        return self._fuse(_l2(np.concatenate(Q)), _l2(np.concatenate(Qt)))

    def fused_similarity(self, gallery_paths, query_texts):
        """RDE's own (S_BGE + S_TSE) / 2, for checking the dual-encoder form.

        Deliberately not named ``similarity``: orp2.cli.score prefers that
        method and would then never save features.
        """
        G, Gt, Q, Qt = self.features(gallery_paths, query_texts)
        s_bge, s_tse = Q @ G.T, Qt @ Gt.T
        if self.fusion == "bge":
            return s_bge
        if self.fusion == "tse":
            return s_tse
        return ((s_bge + s_tse) / 2).astype(np.float32)


def build_rde(repo_root, config, ckpt=None, device=None, fusion="mean", batch=64):
    return RdeEncoder(repo_root, config, ckpt, device=device, batch=batch, fusion=fusion)


# --------------------------------------------------------------------------- #
# TBPS-CLIP (Cao et al., AAAI 2024) -- written against Flame-Chasers/TBPS-CLIP  #
# @ ba090bc: misc/eval.py::test, misc/data.py::build_pedes_data (val_transform), #
# misc/build.py::load_checkpoint (ckpt_type "saved": ckpt["model"]).            #
# --------------------------------------------------------------------------- #
def _torch_load(path):
    """torch.load for third-party author checkpoints.

    PyTorch >= 2.6 defaults to weights_only=True. Some released checkpoints
    (TBPS-CLIP, RaSa) also pickle numpy scalars, e.g. the best score. Allow
    those numpy types first. Fall back to a full unpickle only for checkpoints
    under third_party/ that still fail; those files come from the authors'
    official links fetched by fetch_third_party.ps1."""
    import torch
    try:
        return torch.load(path, map_location="cpu")
    except Exception as e:
        if "weights_only" not in str(e).lower() and "Weights only" not in str(e):
            raise
    import numpy as np
    allow = [np.dtype, np.ndarray]
    try:
        from numpy.core.multiarray import scalar as _scalar
    except Exception:
        from numpy._core.multiarray import scalar as _scalar
    allow.append(_scalar)
    try:
        from numpy._core.multiarray import _reconstruct
        allow.append(_reconstruct)
    except Exception:
        pass
    dtypes = getattr(np, "dtypes", None)
    if dtypes is not None:
        allow += [getattr(dtypes, n) for n in dir(dtypes) if n.endswith("DType")]
    try:
        with torch.serialization.safe_globals(allow):
            return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        if "third_party" not in str(path).replace("\\", "/"):
            raise
        log.warning("[load] %s needs a full unpickle (%s); loading with "
                    "weights_only=False", path, str(e).splitlines()[0][:120])
        return torch.load(path, map_location="cpu", weights_only=False)


def _stub_nltk_if_missing():
    """TBPS-CLIP imports nltk only for EDA caption augmentation (training).
    EDA() also reads the stopwords corpus when the model is built, which needs a
    separate nltk data download. Evaluation never uses it, so when nltk or its
    corpora are unavailable, install an inert stand-in."""
    try:
        from nltk.corpus import stopwords
        stopwords.words("english")
        return
    except Exception:
        pass
    import types
    nltk = types.ModuleType("nltk"); corpus = types.ModuleType("nltk.corpus")
    corpus.stopwords = types.SimpleNamespace(words=lambda *_a, **_k: [])
    corpus.wordnet = types.SimpleNamespace(synsets=lambda *_a, **_k: [])
    nltk.corpus = corpus
    sys.modules["nltk"], sys.modules["nltk.corpus"] = nltk, corpus
    log.info("[tbps] nltk or its corpora unavailable; stubbed (EDA is training-only)")


class TbpsClipEncoder:
    """Dual encoder; cosine of L2-normalised features, as TBPS-CLIP's test()."""

    def __init__(self, repo_root, config, ckpt, device=None, batch=128):
        import torch
        _isolated_import(repo_root)
        for name in ("misc", "text_utils"):
            for k in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
                del sys.modules[k]
        _stub_nltk_if_missing()
        from misc.utils import parse_config
        from misc.caption_dataset import pre_caption
        from model.tbps_model import clip_vitb
        from text_utils.tokenizer import tokenize
        from torchvision import transforms
        self.torch, self.batch, self.tokenize, self.pre_caption = torch, batch, tokenize, pre_caption
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = parse_config(config)
        raw = _torch_load(ckpt)
        state = raw.get("model", raw) if isinstance(raw, dict) else raw
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        # the released checkpoints fix the image size; read it from the
        # positional embedding instead of trusting the config's default
        n_tok = state["visual.positional_embedding"].shape[0] - 1
        res = {192: [384, 128], 196: [224, 224], 162: [288, 144]}.get(n_tok)
        if res is None:
            raise SystemExit(f"[tbps] unexpected visual token count {n_tok}; set input_resolution by hand")
        cfg.experiment.input_resolution = res
        cfg.device = self.device
        n_cls = state["classifier.weight"].shape[0] if "classifier.weight" in state else 11003
        model = clip_vitb(cfg, n_cls)
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad = [k for k in missing if k.startswith(("visual.", "encode_text."))]
        if bad:
            raise SystemExit(f"[tbps] encoder weights missing from {ckpt}: {bad[:5]}")
        self.model = model.to(self.device).eval()
        self.text_length = int(cfg.experiment.text_length)
        self.transform = transforms.Compose([
            transforms.Resize(tuple(res), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        self.tag = f"tbps_clip:{Path(ckpt).parent.name}:{res[0]}x{res[1]}"
        log.info("[tbps] %s, input %s, %d classes", ckpt, res, n_cls)

    def encode_images(self, paths, batch=None):
        from PIL import Image
        t, b, out = self.torch, batch or self.batch, []
        with t.no_grad():
            for i in range(0, len(paths), b):
                ims = []
                for p in paths[i:i + b]:
                    with Image.open(p) as im:
                        ims.append(self.transform(im.convert("RGB")))
                x = t.stack(ims).to(self.device)
                out.append(t.nn.functional.normalize(self.model.encode_image(x).float(), dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def encode_texts(self, texts, batch=None):
        t, b, out = self.torch, batch or self.batch, []
        with t.no_grad():
            for i in range(0, len(texts), b):
                caps = [self.pre_caption(c, 77) for c in texts[i:i + b]]    # TBPS test set: max_words=77
                tok = self.tokenize(caps, context_length=self.text_length).to(self.device)
                out.append(t.nn.functional.normalize(self.model.encode_text(tok).float(), dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def build_tbps_clip(repo_root, config, ckpt, device=None, batch=128, **_):
    return TbpsClipEncoder(repo_root, config, ckpt, device=device, batch=batch)


# --------------------------------------------------------------------------- #
# RaSa (Bai et al., IJCAI 2023) -- written against Flame-Chasers/RaSa @ bd16aa1:#
# Retrieval.py::evaluation (ITC for all pairs, ITM on the top k_test images).  #
# Needs RaSa's own environment (transformers 4.8.1, timm) and the             #
# bert-base-uncased tokenizer/weights (HF cache or a local folder).           #
# --------------------------------------------------------------------------- #
class RasaEncoder:
    """``similarity()``: ITM logits on each query's top-k ITC images.

    One deliberate difference from RaSa's evaluator: images outside the top k
    get their ITC score shifted far below every ITM score (RaSa fills them
    with a constant -100). With a constant, the order of a query's positives
    that fall outside the top k -- exactly the hardest ones -- would be the
    gallery index order, so mINP would be arbitrary. R@1 and the gate are
    unaffected (positions 1..k are identical).
    """

    def __init__(self, repo_root, config, ckpt, device=None, k_test=128, text_encoder="bert-base-uncased",
                 batch=64):
        import torch
        import yaml
        root = _isolated_import(repo_root)
        for name in ("models", "dataset"):
            for k in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
                del sys.modules[k]
        from models.model_person_search import ALBEF
        from models.tokenization_bert import BertTokenizer
        from dataset.utils import pre_caption
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        self.torch, self.batch, self.k = torch, batch, int(k_test)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = yaml.safe_load(open(config, "r", encoding="utf-8"))
        cfg["bert_config"] = str(root / cfg["bert_config"]) if not Path(cfg["bert_config"]).is_absolute() else cfg["bert_config"]
        self.cfg, self.pre_caption = cfg, pre_caption
        self.tok = BertTokenizer.from_pretrained(text_encoder)
        model = ALBEF(config=cfg, text_encoder=text_encoder, tokenizer=self.tok)
        state = _torch_load(ckpt)
        state = state.get("model", state)
        msg = model.load_state_dict(state, strict=False)
        bad = [k for k in msg.missing_keys if k.startswith(("visual_encoder.", "text_encoder.", "itm_head", "vision_proj", "text_proj"))]
        if bad:
            raise SystemExit(f"[rasa] weights missing from {ckpt}: {bad[:5]}")
        self.model = model.to(self.device).eval()
        r = int(cfg["image_res"])
        self.transform = transforms.Compose([
            transforms.Resize((r, r), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])
        self.tag = f"rasa:{Path(ckpt).stem}:k{self.k}"

    def similarity(self, gallery_paths, query_texts):
        from PIL import Image
        t, m, F = self.torch, self.model, self.torch.nn.functional
        dev, mw = self.device, int(self.cfg["max_words"])
        with t.no_grad():
            tf, te, ta = [], [], []
            for i in range(0, len(query_texts), 256):
                caps = [self.pre_caption(c, mw) for c in query_texts[i:i + 256]]
                ti = self.tok(caps, padding="max_length", truncation=True, max_length=mw,
                              return_tensors="pt").to(dev)
                out = m.text_encoder.bert(ti.input_ids, attention_mask=ti.attention_mask, mode="text")
                h = out.last_hidden_state
                te.append(F.normalize(m.text_proj(h[:, 0, :])))
                tf.append(h); ta.append(ti.attention_mask)
            te, tf, ta = t.cat(te), t.cat(tf), t.cat(ta)
            gf, ge = [], []
            for i in range(0, len(gallery_paths), self.batch):
                ims = []
                for p in gallery_paths[i:i + self.batch]:
                    with Image.open(p) as im:
                        ims.append(self.transform(im.convert("RGB")))
                f = m.visual_encoder(t.stack(ims).to(dev))
                ge.append(F.normalize(m.vision_proj(f[:, 0, :]), dim=-1))
                gf.append(f.cpu())
            ge, gf = t.cat(ge), t.cat(gf)
            itc = te @ ge.t()
            k = min(self.k, itc.shape[1])
            S = (itc - 1.0e4).float().cpu()          # keeps ITC order below every ITM score
            for q in range(itc.shape[0]):
                _, idx = itc[q].topk(k)
                enc = gf[idx.cpu()].to(dev)
                out = m.text_encoder.bert(encoder_embeds=tf[q].repeat(k, 1, 1),
                                          attention_mask=ta[q].repeat(k, 1),
                                          encoder_hidden_states=enc,
                                          encoder_attention_mask=t.ones(enc.shape[:-1], dtype=t.long, device=dev),
                                          return_dict=True, mode="fusion")
                S[q, idx.cpu()] = m.itm_head(out.last_hidden_state[:, 0, :])[:, 1].float().cpu()
        return S.numpy().astype(np.float32)


def build_rasa(repo_root, config, ckpt, device=None, k_test=128, text_encoder="bert-base-uncased", **_):
    return RasaEncoder(repo_root, config, ckpt, device=device, k_test=k_test, text_encoder=text_encoder)
