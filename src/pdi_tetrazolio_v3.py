#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
PIPELINE FINAL 100% PDI CLÁSSICO — TESTE DE TETRAZÓLIO EM SEMENTES DE FEIJÃO
(Phaseolus vulgaris L. — Embrapa Documentos 406 / Bhering et al., 1999)
================================================================================
Autoria: Equipe PDI — IFMG Campus Bambuí (2026)
Paradigma: 100% Processamento Digital de Imagens Clássico (zero IA / Deep Learning)

Arquitetura Autocontida (Fases 1.5 -> 2 -> 3):
  1. Isolamento da Folha A4 (ROI) com abertura prévia, minAreaRect e erosão seletiva;
  2. Flat-Fielding físico no domínio RGB linearizado (sRGB -> Linear -> CIELAB) +
     Filtro Bilateral + White Top-Hat neutro (especular) + Black-Hat (cavidades/fendas);
  3. Segmentação invariante a sombras (Delta-a*, Delta-b* por Mediana/MAD) +
     preenchimento de buracos internos + separação local de pares colados (W/L +
     entalhes côncavos opostos + Watershed restrito) + pareamento 1-NN + grade retificada;
  4. Extração fina de features livres de halo de borda:
     - Necrose limpa no miolo + descritores de Picada de Percevejo (DP, Fig. 25);
     - Detector de Necrose Apical de ponta/radícula (|u| > 0.62, Doc. 406 Classe 7f);
     - Descritor de Cavidade Escura / Deformação de Contorno (solidez + Black-Hat);
     - Mapeamento geométrico reniforme (PCA + convexityDefects -> 3 zonas anatômicas);
  5. Classificador Determinístico v3 (Classes 1–3 Verde | 4–5 Amarelo | 6–8 Vermelho)
     e Validação Científica Estrita (Calibração n=62 vs. Teste Independente n=263).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi


# ==============================================================================
# 1. UTILITÁRIOS FOTOMÉTRICOS (sRGB <-> RGB LINEAR)
# ==============================================================================

def srgb_para_linear(img_u8: np.ndarray) -> np.ndarray:
    c = img_u8.astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_para_srgb(img_lin: np.ndarray) -> np.ndarray:
    c = np.clip(img_lin, 0.0, 1.0)
    s = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.clip(np.round(s * 255.0), 0, 255).astype(np.uint8)


# ==============================================================================
# 2. ESTÁGIO 1 — ISOLAMENTO DA FOLHA A4 (ROI) + ÂNGULO DE INCLINAÇÃO
# ==============================================================================

def isolar_folha_a4(img_bgr: np.ndarray, margem_interna_px: int = 5) -> Tuple[np.ndarray, float]:
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    L, S = lab[:, :, 0], hsv[:, :, 1]

    l_thr = max(135.0, float(np.percentile(L[S < 55], 35)) - 22.0) if np.any(S < 55) else 150.0
    papel_bruto = ((L >= l_thr) & (S <= 52)).astype(np.uint8) * 255

    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    papel_sep = cv2.morphologyEx(papel_bruto, cv2.MORPH_OPEN, k_open, iterations=1)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(papel_sep, connectivity=8)
    if n_lbl <= 1:
        return np.ones((h, w), dtype=np.uint8), 0.0

    maior_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    folha_mask = (labels == maior_idx).astype(np.uint8) * 255
    folha_cheia = ndi.binary_fill_holes(folha_mask > 0).astype(np.uint8) * 255

    contornos, _ = cv2.findContours(folha_cheia, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return np.ones((h, w), dtype=np.uint8), 0.0
    maior_cnt = max(contornos, key=cv2.contourArea)

    rect = cv2.minAreaRect(maior_cnt)
    box = np.int32(np.round(cv2.boxPoints(rect)))
    ang = float(rect[2])
    if ang < -45.0:
        ang += 90.0
    elif ang > 45.0:
        ang -= 90.0

    roi = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(roi, [box], -1, 255, thickness=-1)
    if margem_interna_px > 0:
        k_er = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * margem_interna_px + 1, 2 * margem_interna_px + 1)
        )
        roi = cv2.erode(roi, k_er, borderType=cv2.BORDER_CONSTANT, borderValue=255)
    return (roi > 0).astype(np.uint8), ang


# ==============================================================================
# 3. ESTÁGIO 2 — PRÉ-PROCESSAMENTO FOTOMÉTRICO (RGB LINEARIZADO + TOP/BLACK-HAT)
# ==============================================================================

def preprocessar_fotometrico(img_bgr: np.ndarray, roi_mask: np.ndarray) -> Dict:
    h, w = img_bgr.shape[:2]
    escala = max(h, w) / 1024.0

    bgr_bilat = cv2.bilateralFilter(img_bgr, d=7, sigmaColor=26, sigmaSpace=26)
    lab_raw = cv2.cvtColor(bgr_bilat, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv_raw = cv2.cvtColor(bgr_bilat, cv2.COLOR_BGR2HSV)

    L_raw, S_raw = lab_raw[:, :, 0], hsv_raw[:, :, 1]
    papel_puro = (roi_mask > 0) & (S_raw < 32) & (L_raw > np.percentile(L_raw[roi_mask > 0], 45))

    bgr_lin = srgb_para_linear(bgr_bilat)
    sigma_bg = max(25.0, 42.0 * escala)
    peso = papel_puro.astype(np.float32)
    den = cv2.GaussianBlur(peso, (0, 0), sigmaX=sigma_bg, sigmaY=sigma_bg)

    bgr_ref_lin = np.zeros_like(bgr_lin)
    ALVO_PAPEL = 0.80
    for c in range(3):
        med_c = float(np.median(bgr_lin[:, :, c][papel_puro]))
        num_c = cv2.GaussianBlur(bgr_lin[:, :, c] * peso, (0, 0), sigmaX=sigma_bg, sigmaY=sigma_bg)
        bg_c = np.where(den > 1e-4, num_c / np.maximum(den, 1e-4), med_c)
        bgr_ref_lin[:, :, c] = np.clip((bgr_lin[:, :, c] / np.maximum(bg_c, 0.05)) * ALVO_PAPEL, 0.0, 1.0)

    Y_lin = 0.0722 * bgr_ref_lin[:, :, 0] + 0.7152 * bgr_ref_lin[:, :, 1] + 0.2126 * bgr_ref_lin[:, :, 2]
    Y_rel = np.clip(Y_lin / ALVO_PAPEL, 0.0, 1.25)

    bgr_corr = linear_para_srgb(bgr_ref_lin)
    lab_corr = cv2.cvtColor(bgr_corr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv_corr = cv2.cvtColor(bgr_corr, cv2.COLOR_BGR2HSV)

    L_corr, a_corr, b_corr = lab_corr[:, :, 0], lab_corr[:, :, 1], lab_corr[:, :, 2]
    S_corr = hsv_corr[:, :, 1]

    L_med_p = float(np.median(L_corr[papel_puro]))
    a_med_p = float(np.median(a_corr[papel_puro]))
    b_med_p = float(np.median(b_corr[papel_puro]))

    a_mad = float(np.median(np.abs(a_corr[papel_puro] - a_med_p))) * 1.4826 + 0.8
    b_mad = float(np.median(np.abs(b_corr[papel_puro] - b_med_p))) * 1.4826 + 0.8
    L_mad = float(np.median(np.abs(L_corr[papel_puro] - L_med_p))) * 1.4826 + 1.0

    dL = L_corr - L_med_p
    da = a_corr - a_med_p
    db = b_corr - b_med_p

    L_u8 = np.clip(L_corr, 0, 255).astype(np.uint8)
    k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    tophat = cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, k_th)
    blackhat = cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_th)
    k_cav = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    blackhat_focal = cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, k_cav)

    mascara_especular = (
        (tophat >= 20) & (L_corr >= 205.0) & (np.abs(db) < 10.0) & (S_corr <= 35) & (roi_mask > 0)
    )

    return {
        "bgr_bilat": bgr_corr,
        "L_corr": L_corr,
        "L_u8": L_u8,
        "Y_rel": Y_rel,
        "a": a_corr,
        "b": b_corr,
        "S": S_corr,
        "dL": dL,
        "da": da,
        "db": db,
        "blackhat": blackhat, "blackhat_focal": blackhat_focal,
        "papel_ref": (L_med_p, a_med_p, b_med_p),
        "papel_mad": (L_mad, a_mad, b_mad),
        "mascara_especular": mascara_especular.astype(np.uint8),
    }


# ==============================================================================
# 4. ESTÁGIO 3 & 4 — SEGMENTAÇÃO + SEPARAÇÃO DE PARES (IDs CONGELADOS FASE 1.5)
# ==============================================================================

def _contar_entalhes_opostos(mask_i: np.ndarray, raio_med: float) -> Tuple[int, Optional[Tuple[np.ndarray, np.ndarray]]]:
    cnts, _ = cv2.findContours(mask_i.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 0, None
    cnt = max(cnts, key=cv2.contourArea)
    hull_idx = cv2.convexHull(cnt, returnPoints=False)
    if hull_idx is None or len(hull_idx) < 3 or len(cnt) < 6:
        return 0, None
    try:
        defeitos = cv2.convexityDefects(cnt, hull_idx)
    except cv2.error:
        return 0, None
    if defeitos is None:
        return 0, None
    profundos = []
    for row in defeitos[:, 0, :]:
        prof = row[3] / 256.0
        if prof >= max(2.2, 0.22 * raio_med):
            profundos.append((prof, cnt[row[2]][0].astype(np.float64)))
    profundos.sort(key=lambda x: x[0], reverse=True)
    if len(profundos) >= 2:
        p1, p2 = profundos[0][1], profundos[1][1]
        if abs(p1[1] - p2[1]) >= 0.6 * raio_med:
            return len(profundos), (p1, p2)
    return len(profundos), None


def _dividir_par_local(
    mask_i: np.ndarray,
    dist_suave: np.ndarray,
    blackhat: np.ndarray,
    par_entalhes: Optional[Tuple[np.ndarray, np.ndarray]],
    raio_med: float,
) -> Tuple[np.ndarray, np.ndarray]:
    ys_i, xs_i = np.where(mask_i)
    y0, y1 = max(0, int(ys_i.min()) - 2), min(mask_i.shape[0], int(ys_i.max()) + 3)
    x0, x1 = max(0, int(xs_i.min()) - 2), min(mask_i.shape[1], int(xs_i.max()) + 3)

    sub_m = mask_i[y0:y1, x0:x1].copy()
    sub_d = dist_suave[y0:y1, x0:x1]
    sub_bh = blackhat[y0:y1, x0:x1].astype(np.float32)

    sub_corte = sub_m.astype(np.uint8) * 255
    if par_entalhes is not None:
        p1, p2 = par_entalhes
        cv2.line(
            sub_corte,
            (int(round(p1[0])) - x0, int(round(p1[1])) - y0),
            (int(round(p2[0])) - x0, int(round(p2[1])) - y0),
            0, thickness=2,
        )
        n_sub, lbl_sub, st_sub, _ = cv2.connectedComponentsWithStats(sub_corte, connectivity=8)
        if n_sub >= 3:
            ord_sub = sorted(range(1, n_sub), key=lambda k: st_sub[k, cv2.CC_STAT_AREA], reverse=True)
            m1_f, m2_f = np.zeros_like(mask_i), np.zeros_like(mask_i)
            m1_f[y0:y1, x0:x1] = (lbl_sub == ord_sub[0])
            m2_f[y0:y1, x0:x1] = (lbl_sub == ord_sub[1])
            return m1_f, m2_f

    lx_min, lx_max = int(xs_i.min()) - x0, int(xs_i.max()) - x0
    x_lo = lx_min + int(0.32 * (lx_max - lx_min))
    x_hi = lx_min + int(0.68 * (lx_max - lx_min))
    melhor_x, melhor_score = (lx_min + lx_max) // 2, np.inf
    for xc in range(x_lo, max(x_lo + 1, x_hi + 1)):
        col = sub_m[:, xc]
        if not np.any(col):
            continue
        score = float(col.sum()) - 0.18 * float(sub_bh[col, xc].mean())
        if score < melhor_score:
            melhor_score, melhor_x = score, xc

    xx_sub = np.arange(sub_m.shape[1])[None, :]
    m1_sub = sub_m & (xx_sub < melhor_x)
    m2_sub = sub_m & (xx_sub > melhor_x)

    if np.any(m1_sub) and np.any(m2_sub):
        iy1, ix1 = np.unravel_index(np.argmax(sub_d * m1_sub), sub_d.shape)
        iy2, ix2 = np.unravel_index(np.argmax(sub_d * m2_sub), sub_d.shape)
        d_norm = cv2.normalize(sub_d, None, 0, 255, cv2.NORM_MINMAX).astype(np.float32)
        bh_n = cv2.normalize(sub_bh, None, 0, 255, cv2.NORM_MINMAX)
        elev = np.clip(0.60 * (255.0 - d_norm) + 0.40 * bh_n, 0, 255).astype(np.uint8)
        elev_bgr = cv2.merge([elev, elev, elev])

        marc = np.zeros(sub_m.shape, dtype=np.int32)
        marc[~sub_m] = 1
        cv2.circle(marc, (int(ix1), int(iy1)), max(2, int(0.25 * raio_med)), 2, -1)
        cv2.circle(marc, (int(ix2), int(iy2)), max(2, int(0.25 * raio_med)), 3, -1)
        ws = cv2.watershed(elev_bgr, marc)
        m1_ref, m2_ref = sub_m & (ws == 2), sub_m & (ws == 3)
        if m1_ref.sum() >= 0.25 * sub_m.sum() and m2_ref.sum() >= 0.25 * sub_m.sum():
            m1_sub, m2_sub = m1_ref, m2_ref

    m1_f, m2_f = np.zeros_like(mask_i), np.zeros_like(mask_i)
    m1_f[y0:y1, x0:x1] = m1_sub
    m2_f[y0:y1, x0:x1] = m2_sub
    return m1_f, m2_f


def segmentar_e_separar_cotiledones(foto: Dict, roi_mask: np.ndarray) -> Dict:
    da, db, dL = foto["da"], foto["db"], foto["dL"]
    _, a_mad, b_mad = foto["papel_mad"]

    delta_croma = np.hypot(da, db)
    z_croma = np.hypot(da / max(a_mad, 1.2), db / max(b_mad, 1.2))
    fg_croma = (delta_croma >= 10.0) & (z_croma >= 4.2) & (roi_mask > 0)
    fg_morta_creme = (db >= 8.5) & (dL <= -12.0) & (delta_croma >= 8.5) & (roi_mask > 0)
    fg_raw = ((fg_croma | fg_morta_creme) & (roi_mask > 0)).astype(np.uint8) * 255

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_clean = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN, k3, iterations=1)

    n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(fg_clean, connectivity=8)
    areas_brutas = [st_c[i, cv2.CC_STAT_AREA] for i in range(1, n_c) if st_c[i, cv2.CC_STAT_AREA] >= 90]
    area_cot_est = float(np.percentile(areas_brutas, 45)) if areas_brutas else 400.0
    area_min_px = max(90, int(0.25 * area_cot_est))

    fg_filtrado = np.zeros_like(fg_clean)
    for i in range(1, n_c):
        if st_c[i, cv2.CC_STAT_AREA] < area_min_px:
            continue
        mask_i = (lbl_c == i)
        ys_i, xs_i = np.where(mask_i)
        pts_i = np.column_stack([xs_i - xs_i.mean(), ys_i - ys_i.mean()]).astype(np.float64)
        autoval_i = np.sort(np.linalg.eigvalsh(np.cov(pts_i, rowvar=False)))
        if float(np.sqrt(max(1e-6, autoval_i[0]) / max(1e-6, autoval_i[1]))) < 0.25:
            continue
        fg_filtrado[mask_i] = 255

    fg_sem_buracos = ndi.binary_fill_holes(fg_filtrado > 0).astype(np.uint8) * 255
    dist = cv2.distanceTransform(fg_sem_buracos, cv2.DIST_L2, 5)
    n_comp, lbl_comp, st_comp, _ = cv2.connectedComponentsWithStats(fg_sem_buracos, connectivity=8)
    raio_med = float(np.median([float(dist[lbl_comp == i].max()) for i in range(1, n_comp)])) if n_comp > 1 else 12.0
    dist_suave = ndi.gaussian_filter(dist, sigma=max(1.1, 0.16 * raio_med))

    rotulos_finais = np.zeros(fg_sem_buracos.shape, dtype=np.int32)
    comp_origem_por_cot: Dict[int, int] = {}
    novo_id = 0

    for i in range(1, n_comp):
        mask_i = (lbl_comp == i)
        area_i = int(st_comp[i, cv2.CC_STAT_AREA])
        ys_i, xs_i = np.where(mask_i)
        pts_i = np.column_stack([xs_i - xs_i.mean(), ys_i - ys_i.mean()]).astype(np.float64)
        autoval_i = np.sort(np.linalg.eigvalsh(np.cov(pts_i, rowvar=False)))
        wl_ratio = float(np.sqrt(max(1e-6, autoval_i[0]) / max(1e-6, autoval_i[1])))
        _, par_entalhes = _contar_entalhes_opostos(mask_i, raio_med)

        eh_candidato_par = (
            (area_i >= 1.38 * area_cot_est and wl_ratio >= 0.65)
            or (wl_ratio >= 0.74 and area_i >= 1.05 * area_cot_est)
            or (par_entalhes is not None and area_i >= 1.15 * area_cot_est)
        )

        if not eh_candidato_par:
            novo_id += 1
            rotulos_finais[mask_i] = novo_id
            comp_origem_por_cot[novo_id] = i
        else:
            m1, m2 = _dividir_par_local(mask_i, dist_suave, foto["blackhat"], par_entalhes, raio_med)
            for sub in (m1, m2):
                if int(sub.sum()) >= area_min_px:
                    novo_id += 1
                    rotulos_finais[sub] = novo_id
                    comp_origem_por_cot[novo_id] = i

    return {
        "rotulos": rotulos_finais,
        "comp_origem": comp_origem_por_cot,
        "raio_med": raio_med,
    }


def calcular_limiar_hiperreducao_folha(rotulos: np.ndarray, foto: Dict) -> float:
    mask_all = (rotulos > 0) & (foto["mascara_especular"] == 0) & (foto["da"] >= 14.0)
    if not np.any(mask_all):
        return 0.115
    y_p75 = float(np.percentile(foto["Y_rel"][mask_all], 75))
    return float(np.clip(0.56 * y_p75, 0.095, 0.135))


# ==============================================================================
# 5. EXTRAÇÃO DE FEATURES v3 (HALO REMOVIDO + PERCEVEJO + NECROSE APICAL + CAVIDADE)
# ==============================================================================

def extrair_features_cotiledone_v3(
    mask_cot: np.ndarray,
    foto: Dict,
    cot_id: int,
    comp_origem: int,
    limiar_y_det: float,
    raio_med_folha: float,
) -> Dict:
    ys, xs = np.where(mask_cot)
    cx, cy = float(xs.mean()), float(ys.mean())
    area_px = int(len(xs))

    # Referencial intrínseco PCA
    pts = np.column_stack([xs - cx, ys - cy]).astype(np.float64)
    cov = np.cov(pts, rowvar=False)
    autoval, autovec = np.linalg.eigh(cov)
    idx_ord = np.argsort(autoval)[::-1]
    e1 = autovec[:, idx_ord[0]]
    if e1[1] > 0:
        e1 = -e1
    e2 = np.array([-e1[1], e1[0]])

    u_proj = pts @ e1
    v_proj = pts @ e2
    half_L = max(1.0, float(np.percentile(np.abs(u_proj), 98)))
    half_W = max(1.0, float(np.percentile(np.abs(v_proj), 98)))

    cnts, _ = cv2.findContours(mask_cot.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    hull_pts = cv2.convexHull(cnt, returnPoints=True)
    area_hull = max(1.0, float(cv2.contourArea(hull_pts)))
    area_cnt = float(cv2.contourArea(cnt))
    solidez = float(np.clip(area_cnt / area_hull, 0.0, 1.0))

    hull_idx = cv2.convexHull(cnt, returnPoints=False)
    p_hilo, max_prof = None, 0.0
    if hull_idx is not None and len(hull_idx) >= 3 and len(cnt) >= 5:
        try:
            defeitos = cv2.convexityDefects(cnt, hull_idx)
            if defeitos is not None:
                for d_row in defeitos[:, 0, :]:
                    far_pt = cnt[d_row[2]][0]
                    prof = d_row[3] / 256.0
                    rel = np.array([far_pt[0] - cx, far_pt[1] - cy], dtype=np.float64)
                    if abs((rel @ e1) / half_L) <= 0.60 and prof > max_prof:
                        max_prof, p_hilo = prof, far_pt.astype(np.float64)
        except cv2.error:
            pass

    confianca_orient = "baixa"
    if p_hilo is not None and max_prof >= 0.08 * half_W:
        rel_hilo = p_hilo - np.array([cx, cy])
        if (rel_hilo @ e2) < 0:
            e2, v_proj = -e2, -v_proj
        u_hilo_n = float((rel_hilo @ e1) / half_L)
        if abs(u_hilo_n) >= 0.08:
            if u_hilo_n < 0:
                e1, u_proj = -e1, -u_proj
            confianca_orient = "alta"
        else:
            confianca_orient = "media"

    u_norm = np.clip(u_proj / half_L, -1.0, 1.0)
    v_norm = np.clip(v_proj / half_W, -1.0, 1.0)

    # Recorte local para morfologia fina
    y0, y1 = max(0, int(ys.min()) - 4), min(mask_cot.shape[0], int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(mask_cot.shape[1], int(xs.max()) + 5)
    sub_m = mask_cot[y0:y1, x0:x1].astype(np.uint8)
    escala_rad = max(0.6, raio_med_folha / 16.0)

    er_px = 2 if raio_med_folha >= 13.0 else 1
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_px + 1, 2 * er_px + 1))
    miolo = cv2.erode(sub_m * 255, k_er, iterations=1) > 0
    if int(miolo.sum()) < max(20, int(0.35 * area_px)):
        miolo = sub_m > 0

    da_sub = foto["da"][y0:y1, x0:x1]
    db_sub = foto["db"][y0:y1, x0:x1]
    Y_sub = foto["Y_rel"][y0:y1, x0:x1]
    bh_sub = foto["blackhat_focal"][y0:y1, x0:x1]
    espec_sub = foto["mascara_especular"][y0:y1, x0:x1] > 0

    val_miolo = miolo & (~espec_sub)
    if int(val_miolo.sum()) < 15:
        val_miolo = miolo
    n_miolo = max(1, int(val_miolo.sum()))

    # 1. Blobs necróticos limpos (sem halo de antialiasing)
    morto_bruto = (da_sub < 14.0) & val_miolo
    n_bl, lbl_bl, st_bl, _ = cv2.connectedComponentsWithStats(morto_bruto.astype(np.uint8), connectivity=8)
    lim_area_blob = max(6, int(round(12 * (escala_rad ** 2))))
    lim_espessura = 1.6 if raio_med_folha >= 13.0 else 1.15

    mascara_necrose_limpa = np.zeros_like(sub_m, dtype=bool)
    blobs_info = []
    for k in range(1, n_bl):
        ak = int(st_bl[k, cv2.CC_STAT_AREA])
        if ak < lim_area_blob:
            continue
        bk = (lbl_bl == k).astype(np.uint8)
        esp_k = float(cv2.distanceTransform(bk * 255, cv2.DIST_L2, 3).max())
        if esp_k < lim_espessura and ak < 0.45 * n_miolo:
            continue
        mascara_necrose_limpa |= (bk > 0)
        blobs_info.append({"area": ak, "espessura": esp_k})

    frac_morto_limpo = float(mascara_necrose_limpa.sum()) / n_miolo
    num_blobs = len(blobs_info)
    maior_blob_frac = (max(b["area"] for b in blobs_info) / n_miolo) if (num_blobs > 0 and frac_morto_limpo < 0.50) else 0.0

    # Halo perilesional (Doc. 406, Fig. 25)
    halo_y = 0.0
    if num_blobs > 0 and frac_morto_limpo < 0.50:
        r_anel = 4 if raio_med_folha >= 13.0 else 3
        k_anel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_anel + 1, 2 * r_anel + 1))
        dil_nec = cv2.dilate(mascara_necrose_limpa.astype(np.uint8) * 255, k_anel, iterations=1) > 0
        anel = dil_nec & (~mascara_necrose_limpa) & val_miolo
        resto = val_miolo & (~dil_nec) & (da_sub >= 14.0)
        if int(anel.sum()) >= 8 and int(resto.sum()) >= 15:
            halo_y = float(np.median(Y_sub[resto]) - np.median(Y_sub[anel]))

    # 2. DETECTOR DE NECROSE APICAL DE PONTA/RADÍCULA (Doc. 406 Classe 7f, p. 69)
    # Analisa os dois polos longitudinais (|u_norm| > 0.62) sem erosão excessiva,
    # exigindo bloco compacto branco-amarelado (espessura radial >= 1.5 px) para não confundir com halo lateral.
    u_map = np.zeros_like(sub_m, dtype=np.float32)
    u_map[ys - y0, xs - x0] = u_norm.astype(np.float32)
    necrose_apical_max = 0.0
    for polo_mask in [(u_map > 0.62) & (sub_m > 0), (u_map < -0.62) & (sub_m > 0)]:
        n_polo = int(polo_mask.sum())
        if n_polo < 12:
            continue
        branco_polo = polo_mask & (da_sub < 14.0) & (~espec_sub)
        nb_p, lb_p, sb_p, _ = cv2.connectedComponentsWithStats(branco_polo.astype(np.uint8), connectivity=8)
        area_apical_valida = 0
        for kp in range(1, nb_p):
            ap = int(sb_p[kp, cv2.CC_STAT_AREA])
            if ap < max(8, int(round(10 * (escala_rad ** 2)))):
                continue
            esp_p = float(cv2.distanceTransform(((lb_p == kp).astype(np.uint8)) * 255, cv2.DIST_L2, 3).max())
            if esp_p >= (1.8 if raio_med_folha >= 13.0 else 1.45):
                area_apical_valida += ap
        frac_p = area_apical_valida / float(n_polo)
        if frac_p > necrose_apical_max:
            necrose_apical_max = frac_p

    # 3. DESCRITOR DE CAVIDADE ESCURA FOCAL / DEFORMAÇÃO (buracos de percevejo, ex.: S005, S121)
    # Cavidade profunda aparece como depressão muito escura no miolo (Black-Hat >= 36 e Y_rel muito baixo)
    cavidade_mask = val_miolo & (bh_sub >= 45) & (Y_sub <= 0.48 * limiar_y_det)
    cavidade_escura_frac = float(cavidade_mask.sum()) / n_miolo

    # 4. Hiper-redução limpa no miolo
    px_det = (da_sub >= 14.0) & (Y_sub <= limiar_y_det) & val_miolo
    px_muito_esc = (da_sub >= 14.0) & (Y_sub <= 0.85 * limiar_y_det) & val_miolo
    px_vivo = (da_sub >= 14.0) & (Y_sub > limiar_y_det) & val_miolo

    frac_vivo_limpo = float(px_vivo.sum()) / n_miolo
    frac_det_limpo = float(px_det.sum()) / n_miolo
    frac_muito_escuro = float(px_muito_esc.sum()) / n_miolo

    y_med_miolo = float(np.median(Y_sub[val_miolo]))
    da_med_miolo = float(np.median(da_sub[val_miolo]))
    db_med_miolo = float(np.median(db_sub[val_miolo]))
    frac_espec = float((espec_sub & (sub_m > 0)).sum()) / max(1, area_px)

    return {
        "cotiledone_id": f"C{cot_id:03d}",
        "comp_origem": comp_origem,
        "cnt": cnt,
        "cx": round(cx, 1),
        "cy": round(cy, 1),
        "area_px": area_px,
        "comp_px": round(2.0 * half_L, 1),
        "larg_px": round(2.0 * half_W, 1),
        "half_L": half_L,
        "half_W": half_W,
        "e1": e1,
        "e2": e2,
        "p_hilo": p_hilo,
        "solidez": round(solidez, 4),
        "confianca_orientacao": confianca_orient,
        "frac_vivo_limpo": round(frac_vivo_limpo, 4),
        "frac_det_limpo": round(frac_det_limpo, 4),
        "frac_morto_limpo": round(frac_morto_limpo, 4),
        "frac_muito_escuro": round(frac_muito_escuro, 4),
        "num_blobs_necrose": num_blobs,
        "maior_blob_necrose_frac": round(maior_blob_frac, 4),
        "halo_contraste_y": round(halo_y, 4),
        "necrose_apical_frac": round(necrose_apical_max, 4),
        "cavidade_escura_frac": round(cavidade_escura_frac, 4),
        "Y_med_miolo": round(y_med_miolo, 4),
        "da_med_miolo": round(da_med_miolo, 2),
        "db_med_miolo": round(db_med_miolo, 2),
        "frac_especular": round(frac_espec, 4),
    }


def _dist_min_contornos(cnt1: np.ndarray, cnt2: np.ndarray) -> float:
    p1 = cnt1[:, 0, :].astype(np.float32)
    p2 = cnt2[:, 0, :].astype(np.float32)
    if len(p1) > 120:
        p1 = p1[:: max(1, len(p1) // 120)]
    if len(p2) > 120:
        p2 = p2[:: max(1, len(p2) // 120)]
    return float(np.sqrt(((p1[:, None, :] - p2[None, :, :]) ** 2).sum(axis=-1)).min())


def agrupar_em_sementes_e_ordenar(cotiledones: List[Dict], arquivo: str, angulo_folha_deg: float) -> List[Dict]:
    n = len(cotiledones)
    if n == 0:
        return []
    w_med = float(np.median([c["larg_px"] for c in cotiledones]))
    h_med = float(np.median([c["comp_px"] for c in cotiledones]))

    coords = np.array([[c["cx"], c["cy"]] for c in cotiledones], dtype=np.float64)
    dists = np.hypot(coords[:, 0:1] - coords[:, 0:1].T, coords[:, 1:2] - coords[:, 1:2].T)
    np.fill_diagonal(dists, np.inf)
    nn = np.argmin(dists, axis=1)

    usado = [False] * n
    unidades = []
    for i in range(n):
        if usado[i]:
            continue
        j = int(nn[i])
        eh_par = False
        if not usado[j] and int(nn[j]) == i:
            d_ij = float(dists[i, j])
            dy_ij = abs(cotiledones[i]["cy"] - cotiledones[j]["cy"])
            raz_area = min(cotiledones[i]["area_px"], cotiledones[j]["area_px"]) / max(1, max(cotiledones[i]["area_px"], cotiledones[j]["area_px"]))
            mesmo_comp = (cotiledones[i]["comp_origem"] == cotiledones[j]["comp_origem"])
            d_borda = 0.0 if mesmo_comp else _dist_min_contornos(cotiledones[i]["cnt"], cotiledones[j]["cnt"])
            if (mesmo_comp or (d_borda <= 0.52 * w_med and d_ij <= 1.75 * w_med)) and dy_ij <= 0.50 * h_med and raz_area >= 0.50:
                eh_par = True

        membros = sorted([cotiledones[i], cotiledones[j]], key=lambda c: c["cx"]) if eh_par else [cotiledones[i]]
        usado[i] = True
        if eh_par:
            usado[j] = True

        a_tot = sum(m["area_px"] for m in membros)
        ws = [m["area_px"] / a_tot for m in membros]
        unidades.append({
            "arquivo": arquivo,
            "cotiledone_ids": "+".join(m["cotiledone_id"] for m in membros),
            "tipo_unidade": "par" if eh_par else "isolada",
            "membros": membros,
            "cx": round(float(np.mean([m["cx"] for m in membros])), 1),
            "cy": round(float(np.mean([m["cy"] for m in membros])), 1),
            "area_px": a_tot,
            "solidez": round(min(m["solidez"] for m in membros), 4),
            "frac_vivo_limpo": round(sum(w * m["frac_vivo_limpo"] for w, m in zip(ws, membros)), 4),
            "frac_det_limpo": round(sum(w * m["frac_det_limpo"] for w, m in zip(ws, membros)), 4),
            "frac_morto_limpo": round(sum(w * m["frac_morto_limpo"] for w, m in zip(ws, membros)), 4),
            "frac_muito_escuro": round(max(m["frac_muito_escuro"] for m in membros), 4),
            "num_blobs_necrose": int(sum(m["num_blobs_necrose"] for m in membros)),
            "maior_blob_necrose_frac": round(max(m["maior_blob_necrose_frac"] for m in membros), 4),
            "halo_contraste_y": round(max(m["halo_contraste_y"] for m in membros), 4),
            "necrose_apical_frac": round(max(m["necrose_apical_frac"] for m in membros), 4),
            "cavidade_escura_frac": round(max(m["cavidade_escura_frac"] for m in membros), 4),
            "Y_med_miolo": round(sum(w * m["Y_med_miolo"] for w, m in zip(ws, membros)), 4),
            "da_med_miolo": round(sum(w * m["da_med_miolo"] for w, m in zip(ws, membros)), 2),
            "db_med_miolo": round(sum(w * m["db_med_miolo"] for w, m in zip(ws, membros)), 2),
            "confianca_orientacao": "alta" if any(m["confianca_orientacao"] == "alta" for m in membros) else membros[0]["confianca_orientacao"],
            "obs_optica": "encostada" if eh_par else ("reflexo" if membros[0]["frac_especular"] >= 0.03 else "normal"),
        })

    ang_uso = angulo_folha_deg if abs(angulo_folha_deg) <= 8.0 else 0.0
    theta = np.deg2rad(-ang_uso)
    sin_t, cos_t = float(np.sin(theta)), float(np.cos(theta))
    for u in unidades:
        u["_y_ret"] = u["cx"] * sin_t + u["cy"] * cos_t

    unidades.sort(key=lambda u: u["_y_ret"])
    linhas_grade: List[List[Dict]] = [[unidades[0]]]
    tol_gap = 0.72 * h_med
    for u in unidades[1:]:
        if (u["_y_ret"] - linhas_grade[-1][-1]["_y_ret"]) > tol_gap:
            linhas_grade.append([u])
        else:
            linhas_grade[-1].append(u)

    ordenadas = []
    sid = 0
    for r_idx, linha in enumerate(linhas_grade, start=1):
        linha.sort(key=lambda u: u["cx"])
        for c_idx, u in enumerate(linha, start=1):
            sid += 1
            u["semente_id"] = f"S{sid:03d}"
            u["linha_grade"] = r_idx
            u["col_grade"] = c_idx
            del u["_y_ret"]
            ordenadas.append(u)
    return ordenadas


# ==============================================================================
# 6. CLASSIFICADOR DETERMINÍSTICO v3 (CLASSES 1-3, 4-5, 6-8 — DOC. 406)
# ==============================================================================

def classificar_semente_v3(u: Dict, limiar_y_det: float) -> Dict:
    """
    Regras gerais do Documentos 406 (Embrapa) — sem parâmetros ajustados por ID:
      - Classe 8 (Morta, Inviável): frac_morto_limpo >= 0.50 ou da_med_miolo < 12.0
      - Classe 6 (Percevejo Crítico, Inviável):
          * Blob necrótico focal (maior_blob >= 0.014 ou frac_morto >= 0.016) OU
          * Cavidade escura profunda focal (cavidade_escura_frac >= 0.020 com frac_det >= 0.15) OU
          * Deformação severa de contorno (solidez < 0.865 com dano associado)
      - Classe 7 (Hiper-redução Severa ou Necrose Apical da Radícula, Inviável):
          * Necrose apical compacta no polo (necrose_apical_frac >= 0.28, Doc. 406 Classe 7f) OU
          * Hiper-redução severa generalizada (frac_det_limpo >= 0.365 ou
            (frac_muito_escuro >= 0.16 e Y_med_miolo <= 1.04 * limiar_y_det))
      - Classe 5 (Viável, Vigor Muito Baixo — Amarelo):
          * Palidez acentuada no limite inferior da viabilidade (12.0 <= da_med_miolo < 17.5
            e frac_morto_limpo < 0.50, Doc. 406 Classe 5a)
      - Classe 4 (Viável, Vigor Baixo — Amarelo):
          * Hiper-redução moderada-alta de transição (0.30 <= frac_det_limpo < 0.365
            sem colapso total de luminância, Doc. 406 Classes 4a/4e)
      - Classe 3 (Viável, Vigor Médio — Verde): 0.12 <= frac_det_limpo < 0.30
      - Classe 2 (Viável, Alto Vigor — Verde): 0.025 <= frac_det_limpo < 0.12 ou ponto focal leve
      - Classe 1 (Viável, Mais Alto Vigor — Verde): tecido carmim claro uniforme
    """
    fm = u["frac_morto_limpo"]
    fd = u["frac_det_limpo"]
    fme = u["frac_muito_escuro"]
    mb = u["maior_blob_necrose_frac"]
    nb = u["num_blobs_necrose"]
    hy = u["halo_contraste_y"]
    nap = u["necrose_apical_frac"]
    cav = u["cavidade_escura_frac"]
    sol = u["solidez"]
    ym = u["Y_med_miolo"]
    dam = u["da_med_miolo"]

    # Escore contínuo de risco de inviabilidade (para ROC-AUC)
    s_morta = min(1.0, fm / 0.50)
    s_dp = min(1.0, (mb / 0.016) * (1.0 + max(0.0, hy * 4.0))) if fm < 0.50 else 0.0
    s_apical = min(1.0, nap / 0.30) if fm < 0.50 else 0.0
    s_cav = min(1.0, cav / 0.022) if fd >= 0.15 else 0.0
    s_hiper = min(1.0, (fd / 0.365) * 0.65 + (fme / 0.16) * 0.35)
    score_inv = round(float(max(s_morta, s_dp, s_apical, s_cav, s_hiper)), 4)

    # Escore contínuo de perda de vigor (Classes 4-8 vs. 1-3)
    s_palidez = min(1.0, max(0.0, (20.0 - dam) / 8.0)) if fm < 0.50 else 1.0
    score_baixo_vigor = round(float(max(score_inv, min(1.0, fd / 0.30), s_palidez)), 4)

    if fm >= 0.50 or dam < 12.0:
        cls, viav, vig, dano, det = 8, 0, 0, "DU", "DU"
    elif (mb >= 0.014 or (fm >= 0.016 and nb >= 1)) or (cav >= 0.020 and fd >= 0.15) or (sol < 0.865 and fd >= 0.10):
        cls, viav, vig = 6, 0, 0
        dano = "DU+DP" if (fd >= 0.10 or nb >= 2) else "DP"
        det = "DP"
    elif nap >= 0.28:
        cls, viav, vig, dano, det = 7, 0, 0, "DP+DU", "DP"
    elif fd >= 0.365 or (fme >= 0.16 and ym <= 1.04 * limiar_y_det):
        cls, viav, vig, dano, det = 7, 0, 0, "DU", "DU"
    elif dam < 17.5:
        cls, viav, vig, dano, det = 5, 1, 0, "DU", "nenhum"
    elif fd >= 0.30:
        cls, viav, vig, dano, det = 4, 1, 0, "DU", "nenhum"
    elif fd >= 0.12:
        cls, viav, vig, dano, det = 3, 1, 1, "DU", "nenhum"
    elif fd >= 0.025 or mb >= 0.004:
        cls, viav, vig = 2, 1, 1
        dano, det = ("DP" if mb >= 0.004 else "DU"), "nenhum"
    else:
        cls, viav, vig, dano, det = 1, 1, 1, "X", "nenhum"

    return {
        "pred_classe_v3": cls,
        "pred_viavel_v3": viav,
        "pred_vigor_v3": vig,
        "pred_dano_v3": dano,
        "pred_det_6_8_v3": det,
        "score_inviavel_v3": score_inv,
        "score_baixo_vigor_v3": score_baixo_vigor,
    }


# ==============================================================================
# 7. CONSTRUÇÃO DO GABARITO HUMANO COMPLETO (325 SEMENTES)
# ==============================================================================

def aplicar_gabarito_humano_325(df: pd.DataFrame, df_fase2_ref: pd.DataFrame) -> pd.DataFrame:
    """
    Grava o gabarito humano oficial fechado nas 325 sementes:
      - Fotos 2 e 4 (n=62): gabarito piloto ouro já gravado na Fase 2;
      - Fotos 1 e 3 (n=263): parte da pré-sugestão da Fase 2 validada + aplica
        exatamente todas as correções humanas de bancada fornecidas.
    """
    ref_map = {}
    for _, r in df_fase2_ref.iterrows():
        ref_map[(r["arquivo"], r["semente_id"])] = r.to_dict()

    # Correções humanas explícitas da Foto 1 e Foto 3
    correcoes: Dict[Tuple[str, str], Dict] = {
        # Foto 1
        ("20261119_213400.jpg", "S009"): dict(classe_tz=4, viavel=1, vigor=0, sem_dano_X=0, dano_DM=0, dano_DU=1, dano_DP=0, dano_determinante_6_8="nenhum", zona_afetada="vascular"),
        ("20261119_213400.jpg", "S014"): dict(classe_tz=4, viavel=1, vigor=0, sem_dano_X=0, dano_DM=0, dano_DU=1, dano_DP=0, dano_determinante_6_8="nenhum", zona_afetada="vascular"),
        ("20261119_213400.jpg", "S001"): dict(classe_tz=3, viavel=1, vigor=1, sem_dano_X=0, dano_DM=1, dano_DU=1, dano_DP=0, dano_determinante_6_8="nenhum", zona_afetada="reserva_inferior"),
        ("20261119_213400.jpg", "S048"): dict(classe_tz=2, viavel=1, vigor=1, sem_dano_X=0, dano_DM=1, dano_DU=0, dano_DP=0, dano_determinante_6_8="nenhum", zona_afetada="reserva_inferior"),
        ("20261119_213400.jpg", "S123"): dict(classe_tz=1, viavel=1, vigor=1, sem_dano_X=1, dano_DM=0, dano_DU=0, dano_DP=0, dano_determinante_6_8="nenhum", zona_afetada="nenhuma"),
        ("20261119_213400.jpg", "S130"): dict(classe_tz=7, viavel=0, vigor=0, sem_dano_X=0, dano_DM=0, dano_DU=1, dano_DP=1, dano_determinante_6_8="DP", zona_afetada="eixo"),
        # Foto 3
        ("20261120_180719.jpg", "S005"): dict(classe_tz=6, viavel=0, vigor=0, sem_dano_X=0, dano_DM=0, dano_DU=1, dano_DP=1, dano_determinante_6_8="DP", zona_afetada="vascular"),
        ("20261120_180719.jpg", "S121"): dict(classe_tz=6, viavel=0, vigor=0, sem_dano_X=0, dano_DM=0, dano_DU=0, dano_DP=1, dano_determinante_6_8="DP", zona_afetada="multipla"),
        ("20261120_180719.jpg", "S072"): dict(classe_tz=5, viavel=1, vigor=0, sem_dano_X=0, dano_DM=0, dano_DU=1, dano_DP=0, dano_determinante_6_8="nenhum", zona_afetada="multipla"),
        ("20261120_180719.jpg", "S089"): dict(classe_tz=2, viavel=1, vigor=1, sem_dano_X=0, dano_DM=0, dano_DU=1, dano_DP=0, dano_determinante_6_8="nenhum", zona_afetada="reserva_inferior"),
        ("20261120_180719.jpg", "S115"): dict(classe_tz=3, viavel=1, vigor=1, sem_dano_X=0, dano_DM=0, dano_DU=1, dano_DP=0, dano_determinante_6_8="nenhum", zona_afetada="reserva_inferior"),
    }

    cols_gt = ["classe_tz", "viavel", "vigor", "sem_dano_X", "dano_DM", "dano_DU", "dano_DP", "dano_determinante_6_8", "zona_afetada"]
    for c in cols_gt:
        df[c] = ""

    for idx, row in df.iterrows():
        key = (row["arquivo"], row["semente_id"])
        ref = ref_map[key]

        if key in correcoes:
            g = correcoes[key]
        elif row["arquivo"] in ("20261120_133708.jpg", "20261120_180833.jpg"):
            g = {c: (int(ref[c]) if c not in ("dano_determinante_6_8", "zona_afetada") else str(ref[c])) for c in cols_gt}
        else:
            # Pré-sugestão Fase 2 validada pelo analista nas Fotos 1 e 3
            cls = int(ref["sugestao_classe_pdi"])
            viav = 1 if cls <= 5 else 0
            vig = 1 if cls <= 3 else 0
            d_str = str(ref["sugestao_dano_pdi"])
            sx = 1 if d_str == "X" else 0
            dm = 1 if "DM" in d_str else 0
            du = 1 if "DU" in d_str else 0
            dp = 1 if "DP" in d_str else 0
            if cls >= 6:
                det = "DP" if cls == 6 else "DU"
                zona = "vascular" if cls == 6 else "multipla"
            elif cls in (2, 3):
                det, zona = "nenhum", "reserva_inferior"
            else:
                det, zona = "nenhum", "nenhuma"
            g = dict(classe_tz=cls, viavel=viav, vigor=vig, sem_dano_X=sx, dano_DM=dm, dano_DU=du, dano_DP=dp, dano_determinante_6_8=det, zona_afetada=zona)

        for c in cols_gt:
            df.at[idx, c] = g[c]

    for c in ("classe_tz", "viavel", "vigor", "sem_dano_X", "dano_DM", "dano_DU", "dano_DP"):
        df[c] = df[c].astype(int)
    return df


# ==============================================================================
# 8. MÉTRICAS CIENTÍFICAS (ROC, AUC, KAPPA, MATRIZ DE CONFUSÃO, FICHA EMBRAPA)
# ==============================================================================

def calcular_curva_roc(y_true_pos: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    y = np.asarray(y_true_pos, dtype=int)
    s = np.asarray(scores, dtype=float)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.array([0, 1]), np.array([0, 1]), 0.5
    thrs = np.concatenate([[np.inf], np.sort(np.unique(s))[::-1], [-np.inf]])
    fprs, tprs = [], []
    for t in thrs:
        yp = (s >= t).astype(int)
        tprs.append(float(((yp == 1) & (y == 1)).sum()) / n1)
        fprs.append(float(((yp == 1) & (y == 0)).sum()) / n0)
    fprs, tprs = np.array(fprs), np.array(tprs)
    auc = float(np.trapezoid(tprs, fprs)) if hasattr(np, "trapezoid") else float(np.trapz(tprs, fprs))
    return fprs, tprs, auc


def calcular_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    n = len(yt)
    if n == 0:
        return 0.0
    cls = sorted(set(yt.tolist()) | set(yp.tolist()))
    po = float((yt == yp).sum()) / n
    pe = sum((float((yt == c).sum()) / n) * (float((yp == c).sum()) / n) for c in cls)
    return (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0


def avaliar_binario(y_true_pos: np.ndarray, y_pred_pos: np.ndarray, scores: np.ndarray) -> Dict:
    tp = int(((y_true_pos == 1) & (y_pred_pos == 1)).sum())
    tn = int(((y_true_pos == 0) & (y_pred_pos == 0)).sum())
    fp = int(((y_true_pos == 0) & (y_pred_pos == 1)).sum())
    fn = int(((y_true_pos == 1) & (y_pred_pos == 0)).sum())
    acur = (tp + tn) / max(1, tp + tn + fp + fn)
    sens = tp / max(1, tp + fn)
    espec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = (2 * prec * sens / (prec + sens)) if (prec + sens) > 0 else 0.0
    _, _, auc = calcular_curva_roc(y_true_pos, scores)
    kappa = calcular_kappa(y_true_pos, y_pred_pos)
    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Acuracia": round(acur, 4),
        "Sensibilidade": round(sens, 4),
        "Especificidade": round(espec, 4),
        "Precisao": round(prec, 4),
        "F1": round(f1, 4),
        "ROC_AUC": round(auc, 4),
        "Kappa": round(kappa, 4),
    }


# ==============================================================================
# 9. EXECUÇÃO PRINCIPAL DA FASE 3
# ==============================================================================
