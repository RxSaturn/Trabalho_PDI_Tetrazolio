#!/usr/bin/env python3
"""
run_benchmark.py — Ponto de entrada único para reprodução integral do capítulo:
"AVALIAÇÃO DE MÉTODOS DE VISÃO COMPUTACIONAL PARA ANÁLISE DE VIABILIDADE EM
SEMENTES: ESTUDO EM FEIJÃO COMUM" (IFMG – Campus Bambuí, 2026).

Lê as 4 fotografias laboratoriais públicas em `data/raw/`, executa o pipeline
100% PDI Clássico v3 em CPU (< 4 s), valida contra o gabarito histológico
auditado em `data/processed/ground_truth_feijao_completo_325.csv`, recria as
figuras em `results/figures/` e imprime as Tabelas 1, 2, 3 e 4 exatas.
"""

from pathlib import Path
import sys
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import pdi_tetrazolio_v3 as pdi  # noqa: E402

RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
FIG_DIR = REPO_ROOT / "results" / "figures"

FOTO_SPECS = [
    ("Foto_1_Lote_A.jpg", "20261119_213400.jpg", "Foto 1 (Validação Lote)", "validacao_auditada"),
    ("Foto_2_Piloto_L194.jpg", "20261120_133708.jpg", "Foto 2 (Piloto, L* = 194)", "piloto_calibracao"),
    ("Foto_3_Lote_B.jpg", "20261120_180719.jpg", "Foto 3 (Validação Lote)", "validacao_auditada"),
    ("Foto_4_Piloto_L216.jpg", "20261120_180833.jpg", "Foto 4 (Piloto, L* = 216)", "piloto_calibracao"),
]


def calc_binary_metrics(y_true_pos: np.ndarray, y_pred_pos: np.ndarray, scores: np.ndarray):
    """Calcula VP, VN, FP, FN, Acurácia, Sensib., Especif., Precisão, F1, AUC e Kappa."""
    y_t = y_true_pos.astype(int)
    y_p = y_pred_pos.astype(int)
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    n = tp + tn + fp + fn
    acc = (tp + tn) / n
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    p_e = (((tp + fp) * (tp + fn)) + ((tn + fn) * (tn + fp))) / (n * n)
    kappa = (acc - p_e) / max(1e-12, 1.0 - p_e)

    desc = np.argsort(-scores, kind="mergesort")
    ys_s = scores[desc]
    yt_s = y_t[desc]
    distinct = np.where(np.diff(ys_s))[0]
    thr_idx = np.r_[distinct, yt_s.size - 1]
    tps = np.r_[0, np.cumsum(yt_s)[thr_idx]]
    fps = np.r_[0, 1 + thr_idx - np.cumsum(yt_s)[thr_idx]]
    fpr = fps / fps[-1]
    tpr = tps / tps[-1]
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    auc = float(trapz_fn(tpr, fpr))
    return dict(
        tp=tp, tn=tn, fp=fp, fn=fn,
        acc=acc, sens=sens, spec=spec, prec=prec, f1=f1, auc=auc, kappa=kappa,
        fpr=fpr, tpr=tpr,
    )


def render_figura_1(vis_panels, out_path: Path):
    """Recria a Figura 1 (prancha 2x2 de vereditos semáforo em 300 DPI)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.8), dpi=300, facecolor="white")
    for ax, (vis_bgr, title) in zip(axes.flat, vis_panels):
        ax.imshow(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6, linespacing=1.25)
        ax.axis("off")
    plt.tight_layout(pad=0.9, w_pad=1.2, h_pad=1.2)
    fig.savefig(out_path, format="jpeg", dpi=300, pil_kwargs={"quality": 95, "dpi": (300, 300)})
    plt.close(fig)


def render_grafico_1(df_merged: pd.DataFrame, m_val: dict, m_glb: dict, m_pil: dict, out_path: Path):
    """Recria o Gráfico 1 (Diagnóstico por Lote + Curvas ROC)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300, facecolor="white")

    lotes = [
        ("Foto 1\n(n=130)", "20261119_213400.jpg"),
        ("Foto 3\n(n=133)", "20261120_180719.jpg"),
        ("Foto 2\n(n=31)", "20261120_133708.jpg"),
        ("Foto 4\n(n=31)", "20261120_180833.jpg"),
    ]
    labels, vh, vp, gh, gp = [], [], [], [], []
    for lbl, orig in lotes:
        sub = df_merged[df_merged["arquivo"] == orig]
        labels.append(lbl)
        vh.append(sub["viavel"].mean() * 100.0)
        vp.append(sub["pred_viavel_v3"].mean() * 100.0)
        gh.append(sub["vigor"].mean() * 100.0)
        gp.append(sub["pred_vigor_v3"].mean() * 100.0)

    x = np.arange(len(labels))
    w = 0.19
    ax1.bar(x - 1.5 * w, vh, w, label="Viab. Humana", color="#1F4E79")
    ax1.bar(x - 0.5 * w, vp, w, label="Viab. PDI v3", color="#4F81BD")
    ax1.bar(x + 0.5 * w, gh, w, label="Vigor Humano", color="#2E7D32")
    ax1.bar(x + 1.5 * w, gp, w, label="Vigor PDI v3", color="#81C784")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Percentual (%)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Diagnóstico por Lote: Humano vs. PDI v3", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    ax2.plot(
        m_glb["fpr"], m_glb["tpr"], lw=2.3, color="#1F4E79",
        label=f"Global (N=325 | AUC={m_glb['auc']:.4f})",
    )
    ax2.plot(
        m_val["fpr"], m_val["tpr"], lw=2.0, linestyle="--", color="#D84315",
        label=f"Validação Lote (n=263 | AUC={m_val['auc']:.4f})",
    )
    ax2.plot(
        m_pil["fpr"], m_pil["tpr"], lw=1.8, linestyle=":", color="#2E7D32",
        label=f"Piloto (n=62 | AUC={m_pil['auc']:.4f})",
    )
    ax2.plot([0, 1], [0, 1], lw=1.0, linestyle="-.", color="#9E9E9E", label="Referência Aleatória")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.03)
    ax2.set_xlabel("Taxa de Falsos Positivos (1 − Especificidade)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Sensibilidade (Detecção de Inviáveis)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Curvas ROC — Viabilidade (PDI Clássico v3)", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    plt.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    gt_path = PROC_DIR / "ground_truth_feijao_completo_325.csv"
    df_gt = pd.read_csv(gt_path)

    all_preds = []
    tabela1_rows = []
    vis_panels = []
    panel_letters = ["(a) Lote Foto 1", "(b) Piloto Foto 2", "(c) Lote Foto 3", "(d) Piloto Foto 4"]

    t_total_start = time.perf_counter()
    for (std_name, orig_name, label_t1, particao), p_lbl in zip(FOTO_SPECS, panel_letters):
        img_path = RAW_DIR / std_name
        t0 = time.perf_counter()
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        assert img_bgr is not None, f"Não foi possível abrir {img_path}"

        roi_mask, ang_folha = pdi.isolar_folha_a4(img_bgr, margem_interna_px=5)
        foto = pdi.preprocessar_fotometrico(img_bgr, roi_mask)
        seg = pdi.segmentar_e_separar_cotiledones(foto, roi_mask)
        rotulos = seg["rotulos"]
        limiar_y_det = pdi.calcular_limiar_hiperreducao_folha(rotulos, foto)

        cotiledones = [
            pdi.extrair_features_cotiledone_v3(
                rotulos == cid, foto, cid, seg["comp_origem"][cid], limiar_y_det, seg["raio_med"]
            )
            for cid in range(1, int(rotulos.max()) + 1)
        ]
        unidades = pdi.agrupar_em_sementes_e_ordenar(cotiledones, orig_name, ang_folha)

        vis = img_bgr.copy()
        cnts_roi, _ = cv2.findContours(roi_mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts_roi, -1, (200, 120, 0), 2)

        for u in unidades:
            pred = pdi.classificar_semente_v3(u, limiar_y_det)
            u.update(pred)
            u["arquivo"] = orig_name
            u["arquivo_publico"] = std_name
            u["particao"] = particao
            all_preds.append(u)

            cls_p = pred["pred_classe_v3"]
            cor_v = (0, 0, 235) if cls_p >= 6 else ((0, 195, 255) if cls_p >= 4 else (0, 190, 40))
            for m in u["membros"]:
                cv2.drawContours(vis, [m["cnt"]], -1, cor_v, 2)
            if u["tipo_unidade"] == "par":
                c1, c2 = u["membros"][0], u["membros"][1]
                cv2.line(vis, (int(c1["cx"]), int(c1["cy"])), (int(c2["cx"]), int(c2["cy"])), cor_v, 2)
            cv2.putText(
                vis, f"{u['semente_id'][1:]}:C{cls_p}",
                (int(u["cx"]) - 16, int(u["cy"]) - int(u["membros"][0]["half_L"]) - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, cor_v, 1, cv2.LINE_AA,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        h, w = img_bgr.shape[:2]
        n_sem = len(unidades)
        n_pares = sum(1 for u in unidades if u["tipo_unidade"] == "par")
        n_isol = n_sem - n_pares
        tabela1_rows.append((label_t1, f"{w} x {h}", 8, n_sem, n_isol, n_pares, elapsed_ms, elapsed_ms / n_sem))

        n_verde = sum(1 for u in unidades if u["pred_classe_v3"] <= 3)
        n_amar = sum(1 for u in unidades if u["pred_classe_v3"] in (4, 5))
        n_verm = sum(1 for u in unidades if u["pred_classe_v3"] >= 6)
        extra = "; L* = 194" if "L194" in std_name else ("; L* = 216" if "L216" in std_name else "")
        title = (
            f"{p_lbl} (n = {n_sem}{extra})\n"
            f"Verde (1–3): {n_verde}  |  Amarelo (4–5): {n_amar}  |  Vermelho (6–8): {n_verm}"
        )
        vis_panels.append((vis, title))

    total_s = time.perf_counter() - t_total_start
    df_pred = pd.DataFrame(all_preds)

    gt_cols = [
        "arquivo", "semente_id", "classe_tz", "viavel", "vigor",
        "dano_DM", "dano_DU", "dano_DP", "dano_determinante_6_8",
    ]
    df_m = df_pred.merge(df_gt[gt_cols], on=["arquivo", "semente_id"], how="inner")
    assert len(df_m) == 325, f"Esperado 325 sementes, obtido {len(df_m)}"

    print("=" * 94)
    print(f"BENCHMARK PDI CLÁSSICO v3 — TEMPO TOTAL (4 FOTOS, CPU): {total_s:.2f} s ({total_s*1000/325:.2f} ms/semente)")
    print("=" * 94)

    print("\n--- TABELA 1: Caracterização das imagens, segmentação e tempo em CPU ---")
    print(f"{'Imagem':28s} | {'Resolução':11s} | {'Sem (Isol/Par)':15s} | {'ms/Img':8s} | {'ms/Sem':7s}")
    print("-" * 82)
    for lbl, res, fil, ns, ni, np_, t_img, t_sem in tabela1_rows:
        print(f"{lbl:28s} | {res:11s} | {ns:3d} ({ni:3d}/{np_:2d})    | {t_img:8.1f} | {t_sem:7.2f}")
    mean_img = np.mean([r[6] for r in tabela1_rows])
    mean_sem = sum(r[6] for r in tabela1_rows) / 325.0
    print(f"{'Total / Média Global':28s} | {'4 imagens':11s} | 325 (286/39)    | {mean_img:8.1f} | {mean_sem:7.2f}")

    pil = df_m[df_m["particao"] == "piloto_calibracao"]
    val = df_m[df_m["particao"] == "validacao_auditada"]

    m_viab_pil = calc_binary_metrics((pil["viavel"] == 0).values, (pil["pred_viavel_v3"] == 0).values, pil["score_inviavel_v3"].values)
    m_viab_val = calc_binary_metrics((val["viavel"] == 0).values, (val["pred_viavel_v3"] == 0).values, val["score_inviavel_v3"].values)
    m_viab_glb = calc_binary_metrics((df_m["viavel"] == 0).values, (df_m["pred_viavel_v3"] == 0).values, df_m["score_inviavel_v3"].values)

    m_vig_pil = calc_binary_metrics((pil["vigor"] == 0).values, (pil["pred_vigor_v3"] == 0).values, pil["score_baixo_vigor_v3"].values)
    m_vig_val = calc_binary_metrics((val["vigor"] == 0).values, (val["pred_vigor_v3"] == 0).values, val["score_baixo_vigor_v3"].values)
    m_vig_glb = calc_binary_metrics((df_m["vigor"] == 0).values, (df_m["pred_vigor_v3"] == 0).values, df_m["score_baixo_vigor_v3"].values)

    print("\n--- TABELA 2: Desempenho estatístico (Viabilidade 1-5 vs 6-8 | Vigor 1-3 vs 4-8) ---")
    print(f"{'Desfecho / Partição':28s} | {'VP/VN/FP/FN':14s} | {'Acur.':7s} | {'Sens.':7s} | {'Espec.':7s} | {'F1':6s} | {'AUC':6s} | {'Kappa':6s}")
    print("-" * 98)
    for lbl, m in [
        ("Viab. - Piloto (n=62)", m_viab_pil),
        ("Viab. - Lote Audit. (n=263)", m_viab_val),
        ("Viab. - Global (N=325)", m_viab_glb),
        ("Vigor - Piloto (n=62)", m_vig_pil),
        ("Vigor - Lote Audit. (n=263)", m_vig_val),
        ("Vigor - Global (N=325)", m_vig_glb),
    ]:
        cm = f"{m['tp']}/{m['tn']}/{m['fp']}/{m['fn']}"
        print(f"{lbl:28s} | {cm:14s} | {m['acc']*100:6.2f}% | {m['sens']*100:6.2f}% | {m['spec']*100:6.2f}% | {m['f1']:.4f} | {m['auc']:.4f} | {m['kappa']:.4f}")

    print("\n--- TABELA 3: Diagnóstico agregado por lote (Humano vs. PDI Clássico v3) ---")
    print(f"{'Lote / Fotografia':26s} | {'Viab H/PDI':13s} | {'Desvio':7s} | {'Vigor H/PDI':13s} | {'DU H/PDI':11s} | {'DP H/PDI':11s}")
    print("-" * 94)
    for lbl, orig in [
        ("Foto 1 - Lote A (n=130)", "20261119_213400.jpg"),
        ("Foto 3 - Lote B (n=133)", "20261120_180719.jpg"),
        ("Foto 2 - Piloto (n=31)", "20261120_133708.jpg"),
        ("Foto 4 - Piloto (n=31)", "20261120_180833.jpg"),
    ]:
        s = df_m[df_m["arquivo"] == orig]
        vh, vp = round(s["viavel"].mean() * 100, 1), round(s["pred_viavel_v3"].mean() * 100, 1)
        gh, gp = round(s["vigor"].mean() * 100, 1), round(s["pred_vigor_v3"].mean() * 100, 1)
        duh = round(((s["viavel"] == 0) & (s["dano_determinante_6_8"] == "DU")).mean() * 100, 1)
        dup = round(((s["pred_viavel_v3"] == 0) & (s["pred_det_6_8_v3"] == "DU")).mean() * 100, 1)
        dph = round(((s["viavel"] == 0) & (s["dano_determinante_6_8"] == "DP")).mean() * 100, 1)
        dpp = round(((s["pred_viavel_v3"] == 0) & (s["pred_det_6_8_v3"] == "DP")).mean() * 100, 1)
        dev = vp - vh
        print(f"{lbl:26s} | {vh:4.1f}%/{vp:4.1f}%   | {dev:+5.1f}pp | {gh:4.1f}%/{gp:4.1f}%   | {duh:4.1f}%/{dup:4.1f}% | {dph:4.1f}%/{dpp:4.1f}%")

    print("\n--- TABELA 4: Auditoria das discordâncias de viabilidade (n = 263) ---")
    erros = val[val["viavel"] != val["pred_viavel_v3"]]
    print(f"Total de erros de viabilidade na validação em lote: {len(erros)}/263")
    for _, r in erros.iterrows():
        tipo = "Falso Positivo" if r["pred_viavel_v3"] == 0 else "Falso Negativo"
        print(
            f"  - {r['semente_id']} ({r['arquivo_publico']}): "
            f"Classe Hum={int(r['classe_tz'])} / PDI={int(r['pred_classe_v3'])} | {tipo} | "
            f"frac_det={r['frac_det_limpo']:.4f}, solidez={r['solidez']:.4f}, frac_morto={r['frac_morto_limpo']:.4f}"
        )

    fig1_path = FIG_DIR / "figura_1_vereditos_semaforo.jpg"
    graf1_path = FIG_DIR / "grafico_1_diagnostico_roc.png"
    render_figura_1(vis_panels, fig1_path)
    render_grafico_1(df_m, m_viab_val, m_viab_glb, m_viab_pil, graf1_path)
    print(f"\n[OK] Figuras recriadas em:\n  - {fig1_path}\n  - {graf1_path}")


if __name__ == "__main__":
    main()
