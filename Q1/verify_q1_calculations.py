"""
Verify and compute ALL original and recalculated Worked Examples,
Numerical Examples, In-Class Exercises, Practice Problems, and
Architecture/Programming Calculations from lec9_GAN/GAN.pdf.

Outputs:
  - q1_verified_results.json
  - figures/fig1_minimax_vs_ns_gradients.png
  - figures/fig2_optimal_discriminator_jsd.png
  - figures/fig3_fid_distributions.png
  - figures/fig4_label_smoothing_verification.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, stats
import torch
import torch.nn as nn

OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def bce_loss(p: float, y: float) -> float:
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


def compute_we_bce_table():
    orig_rows = [
        ("real", 1, 0.99, "correct, confident"),
        ("real", 1, 0.50, "undecided"),
        ("real", 1, 0.01, "wrong, confident"),
        ("fake", 0, 0.10, "correct"),
        ("fake", 0, 0.90, "fooled by G"),
    ]
    new_rows = [
        ("real", 1, 0.95, "correct, confident"),
        ("real", 1, 0.45, "slightly uncertain (wrong side)"),
        ("real", 1, 0.05, "wrong, confident"),
        ("fake", 0, 0.15, "correct"),
        ("fake", 0, 0.85, "fooled by G"),
    ]

    def eval_rows(rows):
        out = []
        for inp, y, p, verdict in rows:
            val = bce_loss(p, y)
            # Cross-check with PyTorch BCELoss
            t_val = nn.BCELoss()(
                torch.tensor([p], dtype=torch.float64),
                torch.tensor([float(y)], dtype=torch.float64),
            ).item()
            assert abs(val - t_val) < 1e-12
            out.append({
                "input": inp,
                "label_y": y,
                "d_output_p": p,
                "bce": round(val, 4),
                "bce_3dp": round(val, 3),
                "verdict": verdict,
            })
        return out

    return {"original": eval_rows(orig_rows), "new": eval_rows(new_rows)}


def compute_we1():
    def calc(dx, dgz):
        m = len(dx)
        assert m == len(dgz)
        real_terms = [-math.log(p) for p in dx]
        fake_terms = [-math.log(1.0 - p) for p in dgz]
        l_real = sum(real_terms) / m
        l_fake = sum(fake_terms) / m
        l_d = l_real + l_fake

        # PyTorch cross-check
        crit = nn.BCELoss()
        t_real = crit(torch.tensor(dx, dtype=torch.float64), torch.ones(m, dtype=torch.float64)).item()
        t_fake = crit(torch.tensor(dgz, dtype=torch.float64), torch.zeros(m, dtype=torch.float64)).item()
        assert abs(l_real - t_real) < 1e-12
        assert abs(l_fake - t_fake) < 1e-12
        assert abs(l_d - (t_real + t_fake)) < 1e-12

        return {
            "m": m,
            "D_x": dx,
            "D_G_z": dgz,
            "real_terms": [round(x, 4) for x in real_terms],
            "fake_terms": [round(x, 4) for x in fake_terms],
            "one_minus_D_G_z": [round(1.0 - p, 4) for p in dgz],
            "L_real": round(l_real, 4),
            "L_fake": round(l_fake, 4),
            "L_D": round(l_d, 4),
            "eq_reference_2ln2": round(2 * math.log(2), 4),
            "pct_below_eq": round((2 * math.log(2) - l_d) / (2 * math.log(2)) * 100.0, 2),
        }

    return {
        "original": calc([0.9, 0.8, 0.6], [0.2, 0.3, 0.1]),
        "new": calc([0.85, 0.75, 0.55], [0.25, 0.35, 0.15]),
    }


def compute_we2():
    def calc(p_primary, sweep):
        logit_a = math.log(p_primary / (1.0 - p_primary))
        # PyTorch autograd check for dL/da
        a_t = torch.tensor(logit_a, dtype=torch.float64, requires_grad=True)
        l_mm_t = torch.log(1.0 - torch.sigmoid(a_t))
        l_mm_t.backward()
        g_mm_auto = a_t.grad.item()

        a_t2 = torch.tensor(logit_a, dtype=torch.float64, requires_grad=True)
        l_ns_t = -torch.log(torch.sigmoid(a_t2))
        l_ns_t.backward()
        g_ns_auto = a_t2.grad.item()

        g_mm_exact = -p_primary
        g_ns_exact = -(1.0 - p_primary)
        assert abs(g_mm_auto - g_mm_exact) < 1e-12
        assert abs(g_ns_auto - g_ns_exact) < 1e-12
        assert abs(l_mm_t.item() - math.log(1.0 - p_primary)) < 1e-12
        assert abs(l_ns_t.item() - (-math.log(p_primary))) < 1e-12

        sweep_rows = []
        for p in sweep:
            mm_mag = abs(-p)
            ns_mag = abs(-(1.0 - p))
            sweep_rows.append({
                "D_G_z": p,
                "logit_a": round(math.log(p / (1.0 - p)), 4),
                "L_MM": round(math.log(1.0 - p), 4),
                "L_NS": round(-math.log(p), 4),
                "grad_MM": round(-p, 4),
                "grad_NS": round(-(1.0 - p), 4),
                "ratio_NS_over_MM": round(ns_mag / mm_mag, 4),
            })

        return {
            "D_G_z": p_primary,
            "logit_a": round(logit_a, 4),
            "L_MM": round(math.log(1.0 - p_primary), 4),
            "grad_MM": round(g_mm_exact, 4),
            "grad_MM_autograd": round(g_mm_auto, 6),
            "L_NS": round(-math.log(p_primary), 4),
            "grad_NS": round(g_ns_exact, 4),
            "grad_NS_autograd": round(g_ns_auto, 6),
            "strength_ratio_NS_to_MM": round((1.0 - p_primary) / p_primary, 4),
            "sweep": sweep_rows,
        }

    return {
        "original": calc(0.10, [0.10, 0.50, 0.90]),
        "new": calc(0.15, [0.15, 0.50, 0.85]),
    }


def compute_we3_and_we4():
    def calc(p_data, p_g):
        assert abs(sum(p_data) - 1.0) < 1e-12
        assert abs(sum(p_g) - 1.0) < 1e-12
        d_star = [pd / (pd + pg) for pd, pg in zip(p_data, p_g)]
        v_real_terms = [pd * math.log(ds) for pd, ds in zip(p_data, d_star)]
        v_fake_terms = [pg * math.log(1.0 - ds) for pg, ds in zip(p_g, d_star)]
        v_val = sum(v_real_terms) + sum(v_fake_terms)

        # JSD calculation for WE4
        m_dist = [0.5 * (pd + pg) for pd, pg in zip(p_data, p_g)]
        kl_p_m = sum(pd * math.log(pd / md) for pd, md in zip(p_data, m_dist))
        kl_q_m = sum(pg * math.log(pg / md) for pg, md in zip(p_g, m_dist))
        jsd = 0.5 * kl_p_m + 0.5 * kl_q_m
        c_g_from_jsd = -math.log(4.0) + 2.0 * jsd
        assert abs(v_val - c_g_from_jsd) < 1e-12

        return {
            "p_data": p_data,
            "p_g": p_g,
            "D_star": [round(x, 4) for x in d_star],
            "v_real_terms": [round(x, 4) for x in v_real_terms],
            "v_fake_terms": [round(x, 4) for x in v_fake_terms],
            "sum_v_real": round(sum(v_real_terms), 4),
            "sum_v_fake": round(sum(v_fake_terms), 4),
            "V_Dstar_G": round(v_val, 4),
            "neg_ln4": round(-math.log(4.0), 4),
            "M": [round(x, 4) for x in m_dist],
            "KL_pdata_M": round(kl_p_m, 4),
            "KL_pg_M": round(kl_q_m, 4),
            "JSD": round(jsd, 4),
            "C_G_check": round(c_g_from_jsd, 4),
            "equilibrium_check": {
                "D_star": 0.5,
                "V_eq": round(-math.log(4.0), 4),
                "L_D_eq": round(2 * math.log(2.0), 4),
                "L_GNS_eq": round(math.log(2.0), 4),
                "JSD_eq": 0.0,
            },
        }

    return {
        "original": calc([0.10, 0.20, 0.30, 0.40], [0.40, 0.30, 0.20, 0.10]),
        "new": calc([0.10, 0.20, 0.25, 0.45], [0.30, 0.30, 0.25, 0.15]),
    }


def compute_inclass_ab():
    def calc_a(dx, dgz):
        t_real = -math.log(dx)
        t_fake = -math.log(1.0 - dgz)
        l_d = t_real + t_fake
        l_gns = -math.log(dgz)
        l_gmm = math.log(1.0 - dgz)
        # Verify
        assert abs(l_gmm + t_fake) < 1e-12
        return {
            "D_x": dx,
            "D_G_z": dgz,
            "neg_ln_Dx": round(t_real, 4),
            "neg_ln_1mDGz": round(t_fake, 4),
            "L_D": round(l_d, 4),
            "L_GNS": round(l_gns, 4),
            "L_GMM": round(l_gmm, 4),
        }

    def calc_b(pd, pg):
        return {
            "p_data": pd,
            "p_g": pg,
            "D_star": round(pd / (pd + pg), 4),
            "D_star_missing_mode": 1.0,
            "D_star_equilibrium": 0.5,
        }

    return {
        "exercise_A": {"original": calc_a(0.70, 0.40), "new": calc_a(0.80, 0.35)},
        "exercise_B": {"original": calc_b(0.60, 0.20), "new": calc_b(0.45, 0.30)},
    }


def compute_we5_fid():
    def fid_1d(mu_r, var_r, mu_g, var_g):
        sr = math.sqrt(var_r)
        sg = math.sqrt(var_g)
        mean_term = (mu_r - mu_g) ** 2
        cov_term = var_r + var_g - 2.0 * sr * sg
        total = mean_term + cov_term
        # Check algebraic identity (sr - sg)^2
        assert abs(cov_term - (sr - sg) ** 2) < 1e-12
        return {
            "mu_r": mu_r, "var_r": var_r, "std_r": round(sr, 4),
            "mu_g": mu_g, "var_g": var_g, "std_g": round(sg, 4),
            "mean_term": round(mean_term, 4),
            "cov_term": round(cov_term, 4),
            "FID": round(total, 4),
        }

    def fid_nd(mu_r, cov_r, mu_g, cov_g):
        mu_r = np.asarray(mu_r, dtype=np.float64)
        mu_g = np.asarray(mu_g, dtype=np.float64)
        cov_r = np.asarray(cov_r, dtype=np.float64)
        cov_g = np.asarray(cov_g, dtype=np.float64)
        diff = mu_r - mu_g
        mean_term = float(np.dot(diff, diff))
        covmean = linalg.sqrtm(cov_r @ cov_g)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        trace_term = float(np.trace(cov_r + cov_g - 2.0 * covmean))
        return {
            "mu_r": mu_r.tolist(),
            "diag_cov_r": np.diag(cov_r).tolist(),
            "mu_g": mu_g.tolist(),
            "diag_cov_g": np.diag(cov_g).tolist(),
            "mean_term": round(mean_term, 4),
            "trace_term": round(trace_term, 4),
            "FID": round(mean_term + trace_term, 4),
        }

    orig_a = fid_1d(2.0, 1.0, 3.0, 4.0)
    orig_b = fid_1d(2.0, 1.0, 2.2, 1.21)
    new_a = fid_1d(3.0, 2.25, 4.5, 6.25)
    new_b = fid_1d(3.0, 2.25, 3.3, 2.56)

    new_2d = fid_nd(
        [1.0, 2.0], np.diag([1.0, 4.0]),
        [2.0, 3.5], np.diag([2.25, 1.0]),
    )
    assert abs(new_2d["mean_term"] - 3.25) < 1e-12
    assert abs(new_2d["trace_term"] - 1.25) < 1e-12
    assert abs(new_2d["FID"] - 4.50) < 1e-12

    return {
        "original": {"A": orig_a, "B": orig_b, "better": "B", "note_2d_slide": "mean term 1.25 + trace term 2.00 = FID 3.25"},
        "new": {"A": new_a, "B": new_b, "better": "B", "example_2d": new_2d},
    }


def compute_practice1():
    def calc(dx, dgz):
        m = len(dx)
        real_t = [-math.log(p) for p in dx]
        fake_t = [-math.log(1.0 - p) for p in dgz]
        ns_t = [-math.log(p) for p in dgz]
        mm_t = [math.log(1.0 - p) for p in dgz]
        l_real = sum(real_t) / m
        l_fake = sum(fake_t) / m
        l_d = l_real + l_fake
        l_gns = sum(ns_t) / m
        l_gmm = sum(mm_t) / m
        # Check gradients w.r.t. logit a: |dL_NS/da| = 1-p, |dL_MM/da| = p
        ns_grad_mag = [1.0 - p for p in dgz]
        mm_grad_mag = [p for p in dgz]
        strongest_ns_idx = int(np.argmax(ns_grad_mag)) + 1
        strongest_mm_idx = int(np.argmax(mm_grad_mag)) + 1
        return {
            "m": m,
            "D_x": dx,
            "D_G_z": dgz,
            "neg_ln_Dx": [round(x, 4) for x in real_t],
            "mean_real": round(l_real, 4),
            "neg_ln_1mDGz": [round(x, 4) for x in fake_t],
            "mean_fake": round(l_fake, 4),
            "L_D": round(l_d, 4),
            "neg_ln_DGz": [round(x, 4) for x in ns_t],
            "L_GNS": round(l_gns, 4),
            "ln_1mDGz": [round(x, 4) for x in mm_t],
            "L_GMM": round(l_gmm, 4),
            "ns_grad_mag": [round(x, 4) for x in ns_grad_mag],
            "mm_grad_mag": [round(x, 4) for x in mm_grad_mag],
            "strongest_ns_sample": strongest_ns_idx,
            "strongest_mm_sample": strongest_mm_idx,
        }

    return {
        "original": calc([0.8, 0.9, 0.7, 0.6], [0.3, 0.1, 0.4, 0.2]),
        "new": calc([0.85, 0.92, 0.65, 0.55], [0.25, 0.08, 0.45, 0.18]),
    }


def compute_architecture_and_code():
    def count_params(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters())

    # DCGAN G & D
    class DCGAN_G(nn.Module):
        def __init__(self, z_dim=100):
            super().__init__()
            self.project = nn.Sequential(
                nn.Linear(z_dim, 128 * 7 * 7, bias=False),
                nn.BatchNorm1d(128 * 7 * 7), nn.ReLU(True))
            self.deconv = nn.Sequential(
                nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.ConvTranspose2d(64, 1, 4, 2, 1),
                nn.Tanh())

    class DCGAN_D(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 64, 4, 2, 1),
                nn.LeakyReLU(0.2, True),
                nn.Conv2d(64, 128, 4, 2, 1, bias=False),
                nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True))
            self.classify = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 7 * 7, 1), nn.Sigmoid())

    # MLP G & D
    class MLP_G(nn.Module):
        def __init__(self, z_dim=100, h1=256, h2=512):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(z_dim, h1), nn.LeakyReLU(0.2),
                nn.Linear(h1, h2), nn.LeakyReLU(0.2),
                nn.Linear(h2, 784), nn.Tanh())

    class MLP_D(nn.Module):
        def __init__(self, h1=512, h2=256):
            super().__init__()
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(784, h1), nn.LeakyReLU(0.2),
                nn.Dropout(0.3),
                nn.Linear(h1, h2), nn.LeakyReLU(0.2),
                nn.Dropout(0.3),
                nn.Linear(h2, 1), nn.Sigmoid())

    # Conditional G & D
    class Cond_G(nn.Module):
        def __init__(self, z_dim=100, n_classes=10, emb=50):
            super().__init__()
            self.embed = nn.Embedding(n_classes, emb)
            self.project = nn.Sequential(
                nn.Linear(z_dim + emb, 128 * 7 * 7, bias=False),
                nn.BatchNorm1d(128 * 7 * 7), nn.ReLU(True))
            self.deconv = nn.Sequential(
                nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh())

    class Cond_D(nn.Module):
        def __init__(self, n_classes=10):
            super().__init__()
            self.embed = nn.Embedding(n_classes, 28 * 28)
            self.net = nn.Sequential(
                nn.Conv2d(2, 64, 4, 2, 1), nn.LeakyReLU(0.2, True),
                nn.Conv2d(64, 128, 4, 2, 1, bias=False),
                nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),
                nn.Flatten(), nn.Linear(128 * 7 * 7, 1), nn.Sigmoid())

    # Confirm original slide numbers EXACTLY match PyTorch!
    orig_dcgan_g = count_params(DCGAN_G(100))
    orig_dcgan_d = count_params(DCGAN_D())
    orig_mlp_g = count_params(MLP_G(100, 256, 512))
    orig_mlp_d = count_params(MLP_D(512, 256))
    orig_cg = count_params(Cond_G(100, 10, 50))
    orig_cd = count_params(Cond_D(10))

    assert orig_dcgan_g == 771969, f"got {orig_dcgan_g}"
    assert orig_dcgan_d == 138689, f"got {orig_dcgan_d}"
    assert orig_mlp_g == 559632, f"got {orig_mlp_g}"
    assert orig_mlp_d == 533505, f"got {orig_mlp_d}"
    assert orig_cg == 1086069, f"got {orig_cg}"
    assert orig_cd == 147553, f"got {orig_cd}"

    # Recalculated with new hyperparameters: z_dim=128, emb=64, MLP h1=384, h2=768 (D: h1=384, h2=192)
    new_dcgan_g = count_params(DCGAN_G(128))
    new_dcgan_d = count_params(DCGAN_D())  # image size 28x28 unchanged
    new_mlp_g = count_params(MLP_G(128, 384, 768))
    new_mlp_d = count_params(MLP_D(384, 192))
    new_cg = count_params(Cond_G(128, 10, 64))
    new_cd = count_params(Cond_D(10))

    # Also compute explicit 32x32 DCGAN / Conditional architectures matching the new 8->16->32 shape example
    class DCGAN_G_32(nn.Module):
        def __init__(self, z_dim=128):
            super().__init__()
            self.project = nn.Sequential(
                nn.Linear(z_dim, 128 * 8 * 8, bias=False),
                nn.BatchNorm1d(128 * 8 * 8), nn.ReLU(True))
            self.deconv = nn.Sequential(
                nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.ConvTranspose2d(64, 1, 4, 2, 1),
                nn.Tanh())

    class DCGAN_D_32(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 64, 4, 2, 1),
                nn.LeakyReLU(0.2, True),
                nn.Conv2d(64, 128, 4, 2, 1, bias=False),
                nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True))
            self.classify = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 8 * 8, 1), nn.Sigmoid())

    class Cond_D_32(nn.Module):
        def __init__(self, n_classes=10):
            super().__init__()
            self.embed = nn.Embedding(n_classes, 32 * 32)
            self.net = nn.Sequential(
                nn.Conv2d(2, 64, 4, 2, 1), nn.LeakyReLU(0.2, True),
                nn.Conv2d(64, 128, 4, 2, 1, bias=False),
                nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),
                nn.Flatten(), nn.Linear(128 * 8 * 8, 1), nn.Sigmoid())

    new_dcgan_g_32 = count_params(DCGAN_G_32(128))
    new_dcgan_d_32 = count_params(DCGAN_D_32())
    new_cd_32 = count_params(Cond_D_32(10))

    # Transposed conv shape check: H_out = (H_in - 1)*s - 2*p + k
    def convT_out(h_in, k, s, p):
        return (h_in - 1) * s - 2 * p + k

    def conv_out(h_in, k, s, p):
        return (h_in + 2 * p - k) // s + 1

    # Verify with actual PyTorch tensors
    x_orig = torch.randn(1, 128, 7, 7)
    ct1 = nn.ConvTranspose2d(128, 64, 4, 2, 1)(x_orig)
    ct2 = nn.ConvTranspose2d(64, 1, 4, 2, 1)(ct1)
    assert ct1.shape[-1] == convT_out(7, 4, 2, 1) == 14
    assert ct2.shape[-1] == convT_out(14, 4, 2, 1) == 28

    x_new = torch.randn(1, 128, 8, 8)
    nt1 = nn.ConvTranspose2d(128, 64, 4, 2, 1)(x_new)
    nt2 = nn.ConvTranspose2d(64, 1, 4, 2, 1)(nt1)
    assert nt1.shape[-1] == convT_out(8, 4, 2, 1) == 16
    assert nt2.shape[-1] == convT_out(16, 4, 2, 1) == 32

    img_new = torch.randn(1, 1, 32, 32)
    nc1 = nn.Conv2d(1, 64, 4, 2, 1)(img_new)
    nc2 = nn.Conv2d(64, 128, 4, 2, 1)(nc1)
    assert nc1.shape[-1] == conv_out(32, 4, 2, 1) == 16
    assert nc2.shape[-1] == conv_out(16, 4, 2, 1) == 8

    # BCE sanity check
    crit = nn.BCELoss()
    bce_orig = crit(torch.full((4, 1), 0.5), torch.ones(4, 1)).item()
    bce_new = crit(torch.full((4, 1), 0.6), torch.ones(4, 1)).item()

    # DataLoader math
    n_train = 60000
    orig_bs, new_bs = 128, 64
    orig_batches = n_train // orig_bs
    orig_dropped = n_train % orig_bs
    new_batches = n_train // new_bs
    new_dropped = n_train % new_bs

    return {
        "dataloader": {
            "n_train": n_train,
            "original": {"batch_size": orig_bs, "full_batches": orig_batches, "dropped": orig_dropped, "updates_20_epochs": orig_batches * 20},
            "new": {"batch_size": new_bs, "full_batches": new_batches, "dropped": new_dropped, "updates_20_epochs": new_batches * 20},
        },
        "conv_shapes": {
            "original": {"G": "7 -> 14 -> 28", "D": "28 -> 14 -> 7", "params_k_s_p": "4, 2, 1"},
            "new": {"G": "8 -> 16 -> 32", "D": "32 -> 16 -> 8", "params_k_s_p": "4, 2, 1", "flattened_features": 128 * 8 * 8},
        },
        "param_counts": {
            "DCGAN_G": {"original_z100": orig_dcgan_g, "new_z128": new_dcgan_g, "diff": new_dcgan_g - orig_dcgan_g, "new_z128_32x32": new_dcgan_g_32, "diff_32x32": new_dcgan_g_32 - orig_dcgan_g},
            "DCGAN_D": {"original_28x28": orig_dcgan_d, "new_28x28": new_dcgan_d, "new_32x32": new_dcgan_d_32, "diff_32x32": new_dcgan_d_32 - orig_dcgan_d, "note": "Unchanged at 28x28; increases at 32x32 (8x8 flatten)"},
            "MLP_G": {"original_100_256_512": orig_mlp_g, "new_128_384_768": new_mlp_g, "diff": new_mlp_g - orig_mlp_g},
            "MLP_D": {"original_512_256": orig_mlp_d, "new_384_192": new_mlp_d, "diff": new_mlp_d - orig_mlp_d},
            "Cond_G": {"original_z100_emb50": orig_cg, "new_z128_emb64": new_cg, "diff": new_cg - orig_cg},
            "Cond_D": {"original_28x28_c10": orig_cd, "new_28x28_c10": new_cd, "new_32x32_c10": new_cd_32, "diff_32x32": new_cd_32 - orig_cd, "note": "Unchanged at 28x28; increases at 32x32 (Embedding 1024 & 8x8 flatten)"},
        },
        "bce_sanity_check": {
            "original": {"p": 0.5, "y": 1, "bce": round(bce_orig, 4)},
            "new": {"p": 0.6, "y": 1, "bce": round(bce_new, 4)},
        },
    }


def compute_label_smoothing_experiment():
    """
    Theoretical formula:
      With real target alpha (fake target 0):
      L_D = - [ alpha * p_data * ln D + (1 - alpha) * p_data * ln(1 - D) + p_g * ln(1 - D) ]
      dL_D/dD = 0  ==>  D*_smooth(x) = alpha * p_data(x) / (p_data(x) + p_g(x))
      At equilibrium (p_g = p_data): D*_smooth = alpha / 2.

    Also run an actual PyTorch 1-D toy GAN experiment (seed=42, 5 epochs equivalent / 5 logging steps)
    comparing alpha = 1.0 (no smoothing), 0.9 (original slide), and 0.8 (new value).
    """
    theoretical = {}
    for label, alpha in [("no_smoothing_1.0", 1.0), ("original_0.9", 0.9), ("new_0.8", 0.8)]:
        p_d, p_g = 0.6, 0.4
        d_eq = alpha / 2.0
        ld_eq = -(alpha * math.log(d_eq) + (2.0 - alpha) * math.log(1.0 - d_eq))
        lg_eq = -math.log(d_eq)
        theoretical[label] = {
            "alpha": alpha,
            "D_star_eq": round(d_eq, 4),
            "L_D_eq": round(ld_eq, 4),
            "L_G_eq": round(lg_eq, 4),
            "D_star_at_0.6_0.4": round(alpha * p_d / (p_d + p_g), 4),
            "loss_real_at_D_0.95": round(-(alpha * math.log(0.95) + (1 - alpha) * math.log(0.05)), 4),
            "loss_real_at_D_alpha": round(-(alpha * math.log(alpha) + (1 - alpha) * math.log(1 - alpha)), 4) if alpha < 1.0 else 0.0,
        }

    # Actual PyTorch 1-D GAN discriminator convergence experiment
    def run_toy_experiment(alpha: float, seed: int = 42, epochs: int = 5, steps_per_epoch: int = 60, batch_size: int = 128):
        torch.manual_seed(seed)
        np.random.seed(seed)
        G = nn.Sequential(nn.Linear(4, 32), nn.LeakyReLU(0.2), nn.Linear(32, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1))
        D = nn.Sequential(nn.Linear(1, 32), nn.LeakyReLU(0.2), nn.Linear(32, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1), nn.Sigmoid())
        crit = nn.BCELoss()
        opt_D = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.999))
        opt_G = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999))

        history = []
        for ep in range(1, epochs + 1):
            dx_vals, dgz_vals, ld_vals, lg_vals = [], [], [], []
            for _ in range(steps_per_epoch):
                real = torch.randn(batch_size, 1) * 0.5 + 2.0  # Real ~ N(2.0, 0.25)
                z = torch.randn(batch_size, 4)
                fake = G(z)
                real_t = torch.full((batch_size, 1), alpha)
                zeros = torch.zeros(batch_size, 1)
                ones = torch.ones(batch_size, 1)

                d_real = D(real)
                d_fake_det = D(fake.detach())
                loss_D = crit(d_real, real_t) + crit(d_fake_det, zeros)
                opt_D.zero_grad(); loss_D.backward(); opt_D.step()

                d_fake = D(fake)
                loss_G = crit(d_fake, ones)
                opt_G.zero_grad(); loss_G.backward(); opt_G.step()

                dx_vals.append(d_real.mean().item())
                dgz_vals.append(d_fake.mean().item())
                ld_vals.append(loss_D.item())
                lg_vals.append(loss_G.item())

            history.append({
                "epoch": ep,
                "mean_D_x": round(float(np.mean(dx_vals)), 4),
                "mean_D_G_z": round(float(np.mean(dgz_vals)), 4),
                "mean_L_D": round(float(np.mean(ld_vals)), 4),
                "mean_L_G": round(float(np.mean(lg_vals)), 4),
            })
        return history

    exp_10 = run_toy_experiment(1.0)
    exp_09 = run_toy_experiment(0.9)
    exp_08 = run_toy_experiment(0.8)

    return {
        "theoretical": theoretical,
        "pytorch_toy_gan_5epochs": {
            "alpha_1.0": exp_10,
            "alpha_0.9_original": exp_09,
            "alpha_0.8_new": exp_08,
        },
        "setup": "1-D Gaussian GAN (Real ~ N(2.0, 0.25), batch_size=128, 60 steps/epoch x 5 epochs, Adam lr=1e-3, betas=(0.5,0.999), seed=42)",
    }


def make_figures(data):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    navy = "#1B365D"
    teal = "#0E7C7B"
    coral = "#D9534F"
    amber = "#E69F00"
    slate = "#5C6F84"

    # Fig 1: Minimax vs Non-Saturating Loss & Gradient Magnitude
    p = np.linspace(0.02, 0.98, 400)
    l_mm = np.log(1 - p)
    l_ns = -np.log(p)
    g_mm = p
    g_ns = 1 - p

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.plot(p, l_mm, color=coral, lw=2.2, label=r"Minimax: $\ln(1 - D(G(z)))$")
    ax1.plot(p, l_ns, color=navy, lw=2.2, label=r"Non-saturating: $-\ln D(G(z))$")
    ax1.axvline(0.10, color=slate, ls="--", lw=1.2, label="Original: D=0.10")
    ax1.axvline(0.15, color=teal, ls="-.", lw=1.5, label="New: D=0.15")
    ax1.scatter([0.15], [-np.log(0.15)], color=teal, zorder=5, s=55)
    ax1.scatter([0.15], [np.log(0.85)], color=teal, zorder=5, s=55)
    ax1.set_xlabel(r"Discriminator score on fake $D(G(z))$")
    ax1.set_ylabel("Generator loss value")
    ax1.set_title("A. Generator Loss Curves")
    ax1.legend(fontsize=8.5, frameon=True)
    ax1.grid(alpha=0.25)

    ax2.plot(p, g_mm, color=coral, lw=2.2, label=r"$|\partial L_{MM}/\partial a| = D(G(z))$")
    ax2.plot(p, g_ns, color=navy, lw=2.2, label=r"$|\partial L_{NS}/\partial a| = 1 - D(G(z))$")
    ax2.axvline(0.10, color=slate, ls="--", lw=1.2, alpha=0.8)
    ax2.axvline(0.15, color=teal, ls="-.", lw=1.5)
    ax2.scatter([0.15, 0.15], [0.15, 0.85], color=teal, zorder=5, s=55)
    ax2.annotate("NS: 0.85\n(5.67x MM)", xy=(0.15, 0.85), xytext=(0.24, 0.80),
                 arrowprops=dict(arrowstyle="->", color=teal), fontsize=8.5, color=teal, fontweight="bold")
    ax2.annotate("MM: 0.15", xy=(0.15, 0.15), xytext=(0.24, 0.08),
                 arrowprops=dict(arrowstyle="->", color=coral), fontsize=8.5, color=coral, fontweight="bold")
    ax2.set_xlabel(r"Discriminator score on fake $D(G(z))$")
    ax2.set_ylabel(r"Gradient magnitude $|\partial L / \partial a|$")
    ax2.set_title("B. Gradient Signal Strength")
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(alpha=0.25)

    fig.suptitle("Worked Example 2: Minimax vs Non-Saturating Generator Loss (Original 0.10 vs New 0.15)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_minimax_vs_ns_gradients.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Optimal Discriminator D*(x) & Toy Distributions (WE3 & WE4)
    we3_new = data["WE3_WE4"]["new"]
    we3_orig = data["WE3_WE4"]["original"]
    xs = np.arange(1, 5)
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.bar(xs - w/2, we3_new["p_data"], w, color=navy, label=r"$p_{data}$ (new)")
    ax1.bar(xs + w/2, we3_new["p_g"], w, color=amber, label=r"$p_g$ (new)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"x={i}" for i in xs])
    ax1.set_ylabel("Probability Mass")
    ax1.set_ylim(0, 0.55)
    ax1.set_title("A. New Discrete Distributions (WE3)")
    for i, (pd, pg) in enumerate(zip(we3_new["p_data"], we3_new["p_g"])):
        ax1.text(xs[i] - w/2, pd + 0.012, f"{pd:.2f}", ha="center", fontsize=8)
        ax1.text(xs[i] + w/2, pg + 0.012, f"{pg:.2f}", ha="center", fontsize=8)
    ax1.legend(frameon=True, fontsize=9)
    ax1.grid(axis="y", alpha=0.25)

    ax2.plot(xs, we3_orig["D_star"], "o--", color=slate, lw=1.8, markersize=7, label=f"Original D* (V={we3_orig['V_Dstar_G']:.4f})")
    ax2.plot(xs, we3_new["D_star"], "s-", color=teal, lw=2.2, markersize=8, label=f"New D* (V={we3_new['V_Dstar_G']:.4f})")
    ax2.axhline(0.5, color=coral, ls=":", lw=1.5, label="Equilibrium D*=0.50")
    for i, val in enumerate(we3_new["D_star"]):
        # Offset x=4 slightly below marker to avoid colliding with original D*(4)=0.80 circle
        y_off = -0.068 if i == 3 else 0.038
        ax2.text(xs[i], val + y_off, f"{val:.2f}", ha="center", fontsize=8.5, color=teal, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"x={i}" for i in xs])
    ax2.set_ylabel(r"Optimal Discriminator $D^*(x)$")
    ax2.set_ylim(0, 1.0)
    ax2.set_title("B. Optimal Discriminator Comparison")
    ax2.legend(frameon=True, fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.suptitle("Worked Examples 3 & 4: Optimal Discriminator and JSD Verification", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_optimal_discriminator_jsd.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: FID 1-D Gaussian Distributions + Decomposition (WE5 New)
    we5_new = data["WE5_FID"]["new"]
    xgrid = np.linspace(-3.5, 11.5, 500)
    pdf_r = stats.norm.pdf(xgrid, we5_new["A"]["mu_r"], math.sqrt(we5_new["A"]["var_r"]))
    pdf_a = stats.norm.pdf(xgrid, we5_new["A"]["mu_g"], math.sqrt(we5_new["A"]["var_g"]))
    pdf_b = stats.norm.pdf(xgrid, we5_new["B"]["mu_g"], math.sqrt(we5_new["B"]["var_g"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.plot(xgrid, pdf_r, color=navy, lw=2.5, label=r"Real: $\mathcal{N}(3.0, 2.25)$")
    ax1.fill_between(xgrid, pdf_r, color=navy, alpha=0.10)
    ax1.plot(xgrid, pdf_a, color=coral, lw=2.0, ls="--", label=r"Gen A: $\mathcal{N}(4.5, 6.25)$")
    ax1.plot(xgrid, pdf_b, color=teal, lw=2.0, ls="-.", label=r"Gen B: $\mathcal{N}(3.3, 2.56)$")
    ax1.set_xlabel("Feature value x")
    ax1.set_ylabel("Density")
    ax1.set_title("A. Real vs Generated Feature Distributions")
    ax1.legend(fontsize=8.5, frameon=True)
    ax1.grid(alpha=0.25)

    cats = ["Gen A\n(orig)", "Gen B\n(orig)", "Gen A\n(new)", "Gen B\n(new)", "2-D Diag\n(new)"]
    orig_a = data["WE5_FID"]["original"]["A"]
    orig_b = data["WE5_FID"]["original"]["B"]
    m_terms = [orig_a["mean_term"], orig_b["mean_term"], we5_new["A"]["mean_term"], we5_new["B"]["mean_term"], we5_new["example_2d"]["mean_term"]]
    c_terms = [orig_a["cov_term"], orig_b["cov_term"], we5_new["A"]["cov_term"], we5_new["B"]["cov_term"], we5_new["example_2d"]["trace_term"]]
    idx = np.arange(len(cats))
    ax2.bar(idx, m_terms, 0.55, color=navy, label="Mean term ||Δμ||²")
    ax2.bar(idx, c_terms, 0.55, bottom=m_terms, color=amber, label="Covariance / spread term")
    for i, (mt, ct) in enumerate(zip(m_terms, c_terms)):
        ax2.text(i, mt + ct + 0.1, f"{mt+ct:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(idx)
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel("FID (lower is better)")
    ax2.set_ylim(0, 5.2)
    ax2.set_title("B. FID Decomposition: Mean vs Spread")
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Worked Example 5: Fréchet Inception Distance (FID) Recalculation", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_fid_distributions.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Label Smoothing PyTorch Verification (Slide 60)
    ls = data["Label_Smoothing"]["pytorch_toy_gan_5epochs"]
    eps = [r["epoch"] for r in ls["alpha_1.0"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.plot(eps, [r["mean_D_x"] for r in ls["alpha_1.0"]], "o-", color=navy, lw=2, label="D(x), α=1.0 (no smooth)")
    ax1.plot(eps, [r["mean_D_x"] for r in ls["alpha_0.9_original"]], "s--", color=amber, lw=2, label="D(x), α=0.9 (original)")
    ax1.plot(eps, [r["mean_D_x"] for r in ls["alpha_0.8_new"]], "^-.", color=teal, lw=2, label="D(x), α=0.8 (new)")
    ax1.axhline(0.45, color=amber, ls=":", alpha=0.6)
    ax1.axhline(0.40, color=teal, ls=":", alpha=0.6)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mean Discriminator Output D(x)")
    ax1.set_xticks(eps)
    ax1.set_ylim(0.3, 0.75)
    ax1.set_title("A. Real Scores D(x) Over 5 Epochs")
    ax1.legend(fontsize=8.5, frameon=True)
    ax1.grid(alpha=0.25)

    ax2.plot(eps, [r["mean_L_D"] for r in ls["alpha_1.0"]], "o-", color=navy, lw=2, label="L_D, α=1.0")
    ax2.plot(eps, [r["mean_L_D"] for r in ls["alpha_0.9_original"]], "s--", color=amber, lw=2, label="L_D, α=0.9 (original)")
    ax2.plot(eps, [r["mean_L_D"] for r in ls["alpha_0.8_new"]], "^-.", color=teal, lw=2, label="L_D, α=0.8 (new)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Mean Discriminator Loss L_D")
    ax2.set_xticks(eps)
    ax2.set_title("B. Discriminator Loss L_D Over 5 Epochs")
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(alpha=0.25)

    fig.suptitle("Slide 60 Programming Question: One-Sided Label Smoothing Verification (PyTorch)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_label_smoothing_verification.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    results = {
        "source_pdf": "lec9_GAN/GAN.pdf (59 PDF pages; slides numbered 1-60 with #37 skipped in source footer)",
        "Slide10_BCE_Table": compute_we_bce_table(),
        "WE1_Discriminator_Loss": compute_we1(),
        "WE2_Minimax_vs_NS": compute_we2(),
        "WE3_WE4": compute_we3_and_we4(),
        "InClass_AB": compute_inclass_ab(),
        "WE5_FID": compute_we5_fid(),
        "Practice1_MiniBatch": compute_practice1(),
        "Architecture_And_Code": compute_architecture_and_code(),
        "Label_Smoothing": compute_label_smoothing_experiment(),
    }
    json_path = OUT_DIR / "q1_verified_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    make_figures(results)
    print(f"ALL ASSERTIONS PASSED! Saved {json_path} and 4 figures in {FIG_DIR}")
    print("\n--- KEY NEW RESULTS SUMMARY ---")
    print("WE1 new:", results["WE1_Discriminator_Loss"]["new"]["L_real"],
          results["WE1_Discriminator_Loss"]["new"]["L_fake"],
          results["WE1_Discriminator_Loss"]["new"]["L_D"])
    print("WE2 new:", results["WE2_Minimax_vs_NS"]["new"]["L_MM"],
          results["WE2_Minimax_vs_NS"]["new"]["L_NS"],
          "ratio:", results["WE2_Minimax_vs_NS"]["new"]["strength_ratio_NS_to_MM"])
    print("WE3 new D*:", results["WE3_WE4"]["new"]["D_star"], "V:", results["WE3_WE4"]["new"]["V_Dstar_G"])
    print("WE4 new JSD:", results["WE3_WE4"]["new"]["JSD"], "C(G):", results["WE3_WE4"]["new"]["C_G_check"])
    print("ExA new:", results["InClass_AB"]["exercise_A"]["new"])
    print("ExB new:", results["InClass_AB"]["exercise_B"]["new"])
    print("WE5 new FID_A:", results["WE5_FID"]["new"]["A"]["FID"], "FID_B:", results["WE5_FID"]["new"]["B"]["FID"],
          "2D:", results["WE5_FID"]["new"]["example_2d"]["FID"])
    print("Practice1 new:", results["Practice1_MiniBatch"]["new"]["L_D"],
          results["Practice1_MiniBatch"]["new"]["L_GNS"],
          results["Practice1_MiniBatch"]["new"]["L_GMM"])
    print("Param counts:", json.dumps(results["Architecture_And_Code"]["param_counts"], indent=2))


if __name__ == "__main__":
    main()
