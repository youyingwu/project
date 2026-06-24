# -*- coding: utf-8 -*-
"""
cTnI BioFET 單檔分析網站版
--------------------------------------------------
功能：
1. 使用者在瀏覽器上傳單一 CSV / Excel / ZIP 檔案
2. 固定只分析 Channel 1~8，排除 Channel 9
3. 固定將 Index 1~60 等分成 6 個濃度區段：
   原始溶液、0.1、0.5、1、5、10 ng/mL
4. 計算平均、標準差、SEM、CV%、離群點剔除、靈敏度擬合
5. 產生圖片、CSV、TXT、HTML 報告
6. 使用本機 Ollama LLM 精簡說明每個輸出檔案，僅解釋數據與圖片

建議安裝：
pip install flask pandas numpy matplotlib openpyxl requests

執行：
python ctni_llm_web_app.py

瀏覽器開啟：
http://127.0.0.1:5000

Ollama：
本程式預設使用你電腦已有的 llama3.1:latest
如果你的模型名稱不同，請修改 OLLAMA_MODEL。
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import os
import re
import shutil
import textwrap
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import requests
except Exception:  # pragma: no cover
    requests = None

try:
    from flask import Flask, request, redirect, url_for, send_from_directory, render_template_string, flash
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "缺少 Flask，請先安裝：pip install flask pandas numpy matplotlib openpyxl requests"
    ) from exc


# =========================================================
# 你最常需要修改的設定
# =========================================================
SCRIPT_DIR = Path(__file__).resolve().parent
RUNS_DIR = SCRIPT_DIR / "ctni_web_runs"
RUNS_DIR.mkdir(exist_ok=True)

# 你目前 ollama list 實際安裝的是 llama3:latest（gemma3:27b 中文更好但較慢）
OLLAMA_MODEL = "llama3.1:latest"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
USE_OLLAMA = True

# 固定只分析 Channel 1~8，Channel 9 不看
CHANNELS_TO_USE = list(range(1, 9))
EXCLUDED_CHANNELS = [9]

# Index 1~60 等分濃度區段
SEGMENTS = [
    {"label": "原始溶液", "concentration_ng_ml": 0.0, "start_index": 1, "end_index": 10},
    {"label": "0.1 ng/mL", "concentration_ng_ml": 0.1, "start_index": 11, "end_index": 20},
    {"label": "0.5 ng/mL", "concentration_ng_ml": 0.5, "start_index": 21, "end_index": 30},
    {"label": "1 ng/mL", "concentration_ng_ml": 1.0, "start_index": 31, "end_index": 40},
    {"label": "5 ng/mL", "concentration_ng_ml": 5.0, "start_index": 41, "end_index": 50},
    {"label": "10 ng/mL", "concentration_ng_ml": 10.0, "start_index": 51, "end_index": 60},
]

# 訊號欄位優先順序。通常 BioFET 資料會用 DeltaId。
SIGNAL_COLUMN_PRIORITY = ["DeltaId", "deltaid", "Delta ID", "AvgId2", "avgid2", "Id", "Current"]

# 離群值門檻
POINT_OUTLIER_Z_THRESHOLD = 3.5
CHANNEL_OUTLIER_Z_THRESHOLD = 3.5

# 只取 Index 1~60
MIN_INDEX = 1
MAX_INDEX = 60


# =========================================================
# 基本工具
# =========================================================

def now_run_id() -> str:
    return time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]


def safe_filename(name: str) -> str:
    name = name.replace("\\", "_").replace("/", "_")
    name = re.sub(r"[^A-Za-z0-9_.()\-\u4e00-\u9fff]+", "_", name)
    return name[:180]


def robust_zscore(values: pd.Series) -> pd.Series:
    """使用 median/MAD 計算 robust z-score。MAD=0 時改用平均/標準差。"""
    x = pd.to_numeric(values, errors="coerce")
    med = x.median()
    mad = (x - med).abs().median()
    if pd.isna(mad) or mad == 0:
        std = x.std(ddof=1)
        if pd.isna(std) or std == 0:
            return pd.Series(np.zeros(len(x)), index=x.index)
        return (x - x.mean()) / std
    return 0.6745 * (x - med) / mad


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1 - ss_res / ss_tot)


def to_float_or_none(x: Any) -> Optional[float]:
    try:
        if pd.isna(x):
            return None
        return float(x)
    except Exception:
        return None


def compact_json(data: Any, max_chars: int = 8000) -> str:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if len(text) > max_chars:
        return text[:max_chars] + "\n...（內容過長，已截斷）"
    return text


# =========================================================
# 檔案讀取
# =========================================================

@dataclass
class LoadedData:
    dataframe: pd.DataFrame
    source_name: str
    source_member: Optional[str] = None


def find_header_line(lines: List[str]) -> int:
    """找出真正資料表頭所在列。儀器 CSV 前方常有 metadata。"""
    for i, line in enumerate(lines):
        low = line.lower()
        if "channel" in low and "index" in low:
            return i
    return 0


def read_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    encodings = ["utf-16le", "utf-16", "utf-8-sig", "utf-8", "big5", "cp950", "latin1"]
    last_error: Optional[Exception] = None
    for enc in encodings:
        try:
            text = file_bytes.decode(enc)
            # 避免錯誤編碼造成大量 \x00
            if text.count("\x00") > max(10, len(text) // 50):
                continue
            lines = text.splitlines()
            header_idx = find_header_line(lines)
            data_text = "\n".join(lines[header_idx:])
            df = pd.read_csv(io.StringIO(data_text))
            if len(df.columns) >= 3:
                return df
        except Exception as exc:
            last_error = exc
    raise ValueError(f"CSV 讀取失敗，請確認編碼或格式。最後錯誤：{last_error}")


def read_excel_bytes(file_bytes: bytes) -> pd.DataFrame:
    raw = pd.read_excel(io.BytesIO(file_bytes), header=None)
    header_idx = 0
    for i in range(min(len(raw), 50)):
        row_text = " ".join(str(x).lower() for x in raw.iloc[i].tolist())
        if "channel" in row_text and "index" in row_text:
            header_idx = i
            break
    header = raw.iloc[header_idx].astype(str).str.strip().tolist()
    df = raw.iloc[header_idx + 1:].copy()
    df.columns = header
    df = df.dropna(how="all")
    return df


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # 有些欄位可能有奇怪空白或 BOM
    rename = {}
    for c in df.columns:
        key = re.sub(r"\s+", "", str(c).strip().lower().replace("\ufeff", ""))
        if key == "channel":
            rename[c] = "Channel"
        elif key == "index":
            rename[c] = "Index"
        elif key == "deltaid":
            rename[c] = "DeltaId"
        elif key == "avgid1":
            rename[c] = "AvgId1"
        elif key == "avgid2":
            rename[c] = "AvgId2"
        elif key == "interval":
            rename[c] = "Interval"
    df = df.rename(columns=rename)
    return df


def has_required_columns(df: pd.DataFrame) -> bool:
    df = normalize_columns(df)
    return "Channel" in df.columns and "Index" in df.columns


def load_uploaded_file(file_bytes: bytes, filename: str) -> LoadedData:
    lower = filename.lower()

    if lower.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            candidates = [
                n for n in zf.namelist()
                if not n.endswith("/")
                and not Path(n).name.startswith("~$")
                and not Path(n).name.lower().startswith("temp")
                and n.lower().endswith((".csv", ".xlsx", ".xls"))
            ]
            if not candidates:
                raise ValueError("ZIP 裡面找不到 CSV 或 Excel 檔。")

            errors = []
            for member in candidates:
                data = zf.read(member)
                try:
                    if member.lower().endswith(".csv"):
                        df = read_csv_bytes(data)
                    else:
                        df = read_excel_bytes(data)
                    df = normalize_columns(df)
                    if has_required_columns(df):
                        return LoadedData(df, source_name=filename, source_member=member)
                    errors.append(f"{member}: 缺少 Channel / Index 欄位")
                except Exception as exc:
                    errors.append(f"{member}: {exc}")
            raise ValueError("ZIP 內沒有可分析的資料檔。\n" + "\n".join(errors[:10]))

    if lower.endswith(".csv"):
        df = read_csv_bytes(file_bytes)
        return LoadedData(normalize_columns(df), source_name=filename)

    if lower.endswith((".xlsx", ".xls")):
        df = read_excel_bytes(file_bytes)
        return LoadedData(normalize_columns(df), source_name=filename)

    raise ValueError("只支援 .csv、.xlsx、.xls、.zip。")


def select_signal_column(df: pd.DataFrame) -> str:
    columns = list(df.columns)
    lower_map = {str(c).lower(): c for c in columns}

    for preferred in SIGNAL_COLUMN_PRIORITY:
        if preferred in columns:
            return preferred
        if preferred.lower() in lower_map:
            return lower_map[preferred.lower()]

    numeric_candidates = []
    for c in columns:
        if c in ["Channel", "Index", "Interval"]:
            continue
        numeric = pd.to_numeric(df[c], errors="coerce")
        if numeric.notna().sum() >= 20:
            numeric_candidates.append(c)
    if not numeric_candidates:
        raise ValueError("找不到可分析的數值訊號欄位，請確認是否有 DeltaId / AvgId2 等欄位。")
    return numeric_candidates[-1]


# =========================================================
# 分析流程
# =========================================================

@dataclass
class AnalysisResult:
    run_id: str
    output_dir: Path
    metadata: Dict[str, Any]
    metrics: Dict[str, Any]
    csv_files: List[Dict[str, Any]]
    plot_files: List[Dict[str, Any]]
    text_files: List[Dict[str, Any]]
    explanations: Dict[str, str]
    overall_explanation: str
    zip_path: Path


def assign_segment(index_value: Any) -> Tuple[Optional[str], Optional[float], Optional[int]]:
    try:
        idx = int(float(index_value))
    except Exception:
        return None, None, None

    for seg_i, seg in enumerate(SEGMENTS):
        if seg["start_index"] <= idx <= seg["end_index"]:
            return seg["label"], float(seg["concentration_ng_ml"]), seg_i
    return None, None, None


def clean_and_prepare(df: pd.DataFrame, signal_column: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    df = df.copy()

    if "Channel" not in df.columns or "Index" not in df.columns:
        raise ValueError("資料缺少 Channel 或 Index 欄位。")

    df["Channel"] = pd.to_numeric(df["Channel"], errors="coerce")
    df["Index"] = pd.to_numeric(df["Index"], errors="coerce")
    df[signal_column] = pd.to_numeric(df[signal_column], errors="coerce")

    original_rows = len(df)
    excluded_ch9_rows = int((df["Channel"] == 9).sum())

    df = df[df["Channel"].isin(CHANNELS_TO_USE)].copy()
    df = df[(df["Index"] >= MIN_INDEX) & (df["Index"] <= MAX_INDEX)].copy()
    df = df.dropna(subset=["Channel", "Index", signal_column]).copy()

    seg_info = df["Index"].apply(assign_segment)
    df["segment_label"] = seg_info.apply(lambda x: x[0])
    df["concentration_ng_ml"] = seg_info.apply(lambda x: x[1])
    df["segment_order"] = seg_info.apply(lambda x: x[2])
    df = df.dropna(subset=["segment_label", "concentration_ng_ml", "segment_order"]).copy()

    df["Channel"] = df["Channel"].astype(int)
    df["Index"] = df["Index"].astype(int)
    df["segment_order"] = df["segment_order"].astype(int)
    df["signal"] = df[signal_column].astype(float)

    meta = {
        "original_rows": int(original_rows),
        "rows_after_channel_index_filter": int(len(df)),
        "channel9_excluded_rows": excluded_ch9_rows,
        "signal_column": signal_column,
        "channels_used": CHANNELS_TO_USE,
        "index_range": [MIN_INDEX, MAX_INDEX],
        "segments": SEGMENTS,
    }
    return df, meta


def remove_point_outliers(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    outliers = []
    for (ch, seg), g in df.groupby(["Channel", "segment_label"], sort=False):
        g = g.copy()
        z = robust_zscore(g["signal"])
        g["point_robust_z"] = z
        g["is_point_outlier"] = z.abs() > POINT_OUTLIER_Z_THRESHOLD
        outliers.append(g[g["is_point_outlier"]].copy())
        frames.append(g[~g["is_point_outlier"]].copy())
    clean = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    removed = pd.concat(outliers, ignore_index=True) if outliers else pd.DataFrame()
    return clean, removed


def build_channel_segment_summary(df_clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (seg_order, seg_label, conc, ch), g in df_clean.groupby(
        ["segment_order", "segment_label", "concentration_ng_ml", "Channel"], sort=True
    ):
        mean = g["signal"].mean()
        std = g["signal"].std(ddof=1)
        rows.append({
            "segment_order": int(seg_order),
            "segment_label": seg_label,
            "concentration_ng_ml": float(conc),
            "Channel": int(ch),
            "n_points": int(len(g)),
            "mean_signal": float(mean),
            "std_signal": float(std) if not pd.isna(std) else 0.0,
            "sem_signal": float(std / math.sqrt(len(g))) if len(g) > 1 and not pd.isna(std) else 0.0,
            "median_signal": float(g["signal"].median()),
            "min_signal": float(g["signal"].min()),
            "max_signal": float(g["signal"].max()),
            "cv_percent": float(abs(std / mean) * 100) if mean != 0 and not pd.isna(std) else 0.0,
        })
    summary = pd.DataFrame(rows)

    # 計算每個 Channel 相對於原始溶液的變化量
    if not summary.empty:
        raw = summary[summary["concentration_ng_ml"] == 0][["Channel", "mean_signal"]].rename(
            columns={"mean_signal": "raw_solution_mean_signal"}
        )
        summary = summary.merge(raw, on="Channel", how="left")
        summary["response_delta_from_raw"] = summary["mean_signal"] - summary["raw_solution_mean_signal"]
    return summary


def remove_channel_outliers(channel_summary: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    outliers = []
    for (seg_order, seg_label, conc), g in channel_summary.groupby(
        ["segment_order", "segment_label", "concentration_ng_ml"], sort=True
    ):
        g = g.copy()
        # 原始溶液也可以偵測，但通常不應刪太多；門檻設在 robust z > 3.5
        z = robust_zscore(g["mean_signal"])
        g["channel_robust_z"] = z
        g["is_channel_outlier"] = z.abs() > CHANNEL_OUTLIER_Z_THRESHOLD
        outliers.append(g[g["is_channel_outlier"]].copy())
        frames.append(g[~g["is_channel_outlier"]].copy())
    clean = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    removed = pd.concat(outliers, ignore_index=True) if outliers else pd.DataFrame()
    return clean, removed


def build_concentration_summary(channel_clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (seg_order, seg_label, conc), g in channel_clean.groupby(
        ["segment_order", "segment_label", "concentration_ng_ml"], sort=True
    ):
        mean_signal = g["mean_signal"].mean()
        std_signal = g["mean_signal"].std(ddof=1)
        mean_response = g["response_delta_from_raw"].mean()
        std_response = g["response_delta_from_raw"].std(ddof=1)
        rows.append({
            "segment_order": int(seg_order),
            "segment_label": seg_label,
            "concentration_ng_ml": float(conc),
            "n_channels": int(len(g)),
            "mean_signal": float(mean_signal),
            "std_signal_across_channels": float(std_signal) if not pd.isna(std_signal) else 0.0,
            "sem_signal_across_channels": float(std_signal / math.sqrt(len(g))) if len(g) > 1 and not pd.isna(std_signal) else 0.0,
            "cv_percent_signal": float(abs(std_signal / mean_signal) * 100) if mean_signal != 0 and not pd.isna(std_signal) else 0.0,
            "mean_response_delta_from_raw": float(mean_response),
            "std_response_delta_from_raw": float(std_response) if not pd.isna(std_response) else 0.0,
            "sem_response_delta_from_raw": float(std_response / math.sqrt(len(g))) if len(g) > 1 and not pd.isna(std_response) else 0.0,
            "cv_percent_response": float(abs(std_response / mean_response) * 100) if mean_response != 0 and not pd.isna(std_response) else 0.0,
        })
    return pd.DataFrame(rows)


def fit_sensitivity(conc_summary: pd.DataFrame) -> Dict[str, Any]:
    fit_df = conc_summary[conc_summary["concentration_ng_ml"] > 0].copy()
    fit_df = fit_df.dropna(subset=["concentration_ng_ml", "mean_response_delta_from_raw"])

    result: Dict[str, Any] = {
        "fit_signal": "mean_response_delta_from_raw",
        "n_fit_points": int(len(fit_df)),
        "linear_model": "response = slope * concentration_ng_ml + intercept",
        "log10_model": "response = slope * log10(concentration_ng_ml) + intercept",
    }

    if len(fit_df) < 2:
        result.update({
            "sensitivity_linear_per_ng_ml": None,
            "linear_intercept": None,
            "linear_r2": None,
            "sensitivity_log10_per_decade": None,
            "log10_intercept": None,
            "log10_r2": None,
            "warning": "有效濃度點少於 2 個，無法擬合靈敏度。",
        })
        return result

    x = fit_df["concentration_ng_ml"].to_numpy(dtype=float)
    y = fit_df["mean_response_delta_from_raw"].to_numpy(dtype=float)

    # Linear fit
    linear_slope, linear_intercept = np.polyfit(x, y, 1)
    y_linear = linear_slope * x + linear_intercept
    linear_r2 = r2_score(y, y_linear)

    # Log10 fit
    logx = np.log10(x)
    log_slope, log_intercept = np.polyfit(logx, y, 1)
    y_log = log_slope * logx + log_intercept
    log_r2 = r2_score(y, y_log)

    # LOD：輸出兩種常見估法，避免只有一種造成誤解
    raw_row = conc_summary[conc_summary["concentration_ng_ml"] == 0]
    lowest_row = fit_df.sort_values("concentration_ng_ml").head(1)
    sigma_blank = float(raw_row["std_signal_across_channels"].iloc[0]) if not raw_row.empty else float("nan")
    sigma_lowest = float(lowest_row["std_response_delta_from_raw"].iloc[0]) if not lowest_row.empty else float("nan")
    lowest_conc = float(lowest_row["concentration_ng_ml"].iloc[0]) if not lowest_row.empty else float("nan")

    abs_linear_slope = abs(float(linear_slope))
    lod_by_blank = 3.3 * sigma_blank / abs_linear_slope if abs_linear_slope > 0 and not math.isnan(sigma_blank) else float("nan")
    lod_by_lowest = 3.3 * sigma_lowest / abs_linear_slope if abs_linear_slope > 0 and not math.isnan(sigma_lowest) else float("nan")

    result.update({
        "sensitivity_linear_per_ng_ml": float(linear_slope),
        "abs_sensitivity_linear_per_ng_ml": abs_linear_slope,
        "linear_intercept": float(linear_intercept),
        "linear_r2": float(linear_r2),
        "sensitivity_log10_per_decade": float(log_slope),
        "abs_sensitivity_log10_per_decade": abs(float(log_slope)),
        "log10_intercept": float(log_intercept),
        "log10_r2": float(log_r2),
        "best_fit_suggestion": "log10" if log_r2 >= linear_r2 else "linear",
        "estimated_lod_ng_ml_by_blank_linear": float(lod_by_blank),
        "estimated_lod_ng_ml_by_lowest_linear": float(lod_by_lowest),
        "lod_formula": "LOD = 3.3 * sigma / abs(sensitivity)",
        "sigma_blank_raw_solution": sigma_blank,
        "sigma_lowest_concentration": sigma_lowest,
        "lowest_concentration_ng_ml": lowest_conc,
    })
    return result


# =========================================================
# 繪圖
# =========================================================

def set_plot_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        # 讓中文段名（例如「原始溶液」）能正常顯示，優先用 Windows 內建中文字型
        "font.sans-serif": ["Microsoft JhengHei", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })


def save_raw_signal_plot(df: pd.DataFrame, output_path: Path, signal_label: str) -> None:
    set_plot_style()
    plt.figure(figsize=(10, 5.5))
    for ch in CHANNELS_TO_USE:
        g = df[df["Channel"] == ch].sort_values("Index")
        if not g.empty:
            plt.plot(g["Index"], g["signal"], marker="o", linewidth=1.2, markersize=3, label=f"Ch {ch}")
    for seg in SEGMENTS:
        plt.axvline(seg["start_index"], linestyle="--", linewidth=0.8, alpha=0.4)
    plt.xlabel("Index")
    plt.ylabel(signal_label)
    plt.title("Raw signal by index and channel")
    plt.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_sensitivity_linear_plot(conc_summary: pd.DataFrame, fit: Dict[str, Any], output_path: Path) -> None:
    set_plot_style()
    plot_df = conc_summary[conc_summary["concentration_ng_ml"] > 0].sort_values("concentration_ng_ml")
    plt.figure(figsize=(8, 5.2))
    plt.errorbar(
        plot_df["concentration_ng_ml"],
        plot_df["mean_response_delta_from_raw"],
        yerr=plot_df["sem_response_delta_from_raw"],
        marker="o",
        capsize=4,
        linestyle="none",
        label="Mean response ± SEM",
    )
    if fit.get("sensitivity_linear_per_ng_ml") is not None and len(plot_df) >= 2:
        x_line = np.linspace(plot_df["concentration_ng_ml"].min(), plot_df["concentration_ng_ml"].max(), 100)
        y_line = fit["sensitivity_linear_per_ng_ml"] * x_line + fit["linear_intercept"]
        plt.plot(x_line, y_line, linewidth=1.6, label=f"Linear fit, R²={fit['linear_r2']:.4f}")
    plt.xlabel("cTnI concentration (ng/mL)")
    plt.ylabel("Response delta from raw solution")
    plt.title("Sensitivity curve - linear concentration axis")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_sensitivity_log_plot(conc_summary: pd.DataFrame, fit: Dict[str, Any], output_path: Path) -> None:
    set_plot_style()
    plot_df = conc_summary[conc_summary["concentration_ng_ml"] > 0].sort_values("concentration_ng_ml")
    plt.figure(figsize=(8, 5.2))
    plt.errorbar(
        plot_df["concentration_ng_ml"],
        plot_df["mean_response_delta_from_raw"],
        yerr=plot_df["sem_response_delta_from_raw"],
        marker="o",
        capsize=4,
        linestyle="none",
        label="Mean response ± SEM",
    )
    if fit.get("sensitivity_log10_per_decade") is not None and len(plot_df) >= 2:
        x_line = np.logspace(
            np.log10(plot_df["concentration_ng_ml"].min()),
            np.log10(plot_df["concentration_ng_ml"].max()),
            100,
        )
        y_line = fit["sensitivity_log10_per_decade"] * np.log10(x_line) + fit["log10_intercept"]
        plt.plot(x_line, y_line, linewidth=1.6, label=f"Log10 fit, R²={fit['log10_r2']:.4f}")
    plt.xscale("log")
    plt.xlabel("cTnI concentration (ng/mL, log scale)")
    plt.ylabel("Response delta from raw solution")
    plt.title("Sensitivity curve - log concentration axis")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_individual_channel_plot(channel_summary: pd.DataFrame, output_path: Path) -> None:
    set_plot_style()
    plot_df = channel_summary[channel_summary["concentration_ng_ml"] > 0].copy()
    plt.figure(figsize=(9, 5.2))
    for ch in CHANNELS_TO_USE:
        g = plot_df[plot_df["Channel"] == ch].sort_values("concentration_ng_ml")
        if not g.empty:
            plt.plot(g["concentration_ng_ml"], g["response_delta_from_raw"], marker="o", linewidth=1.2, label=f"Ch {ch}")
    plt.xscale("log")
    plt.xlabel("cTnI concentration (ng/mL, log scale)")
    plt.ylabel("Channel response delta from raw solution")
    plt.title("Individual channel response curves")
    plt.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_cv_plot(conc_summary: pd.DataFrame, output_path: Path) -> None:
    set_plot_style()
    plot_df = conc_summary.sort_values("segment_order")
    plt.figure(figsize=(8.5, 5))
    plt.bar(plot_df["segment_label"], plot_df["cv_percent_signal"])
    plt.xlabel("Segment")
    plt.ylabel("CV (%) across channels")
    plt.title("Coefficient of variation by concentration")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


# =========================================================
# LLM 說明
# =========================================================

def call_ollama(prompt: str, system: str = "") -> Tuple[bool, str]:
    if not USE_OLLAMA:
        return False, "Ollama 功能已關閉。"
    if requests is None:
        return False, "找不到 requests 套件，請 pip install requests。"

    full_prompt = prompt if not system else system.strip() + "\n\n" + prompt.strip()
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": full_prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": 8192,
        },
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
        if resp.status_code != 200:
            return False, f"Ollama HTTP {resp.status_code}: {resp.text[:500]}"
        data = resp.json()
        text = data.get("response", "").strip()
        if not text:
            return False, "Ollama 沒有回傳文字。"
        return True, text
    except Exception as exc:
        return False, f"Ollama 呼叫失敗：{exc}"


def sanitize_llm_output(text: str, max_chars: int = 520) -> str:
    """整理 LLM 回覆，避免網頁出現星號與過長廢話。"""
    text = str(text or "").replace("*", "")
    text = text.replace("#", "")
    text = re.sub(r"[\t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    remove_phrases = [
        "這個檔案是在看什麼",
        "從結果看出什麼狀況",
        "這筆資料適不適合拿來報告",
        "建議如何修改或補強",
        "根據提供的數據摘要",
        "以下是分析結果",
        "一、",
        "二、",
        "三、",
        "四、",
    ]
    for phrase in remove_phrases:
        text = text.replace(phrase, "")

    if len(text) > max_chars:
        parts = re.split(r"(?<=[。！？；])", text)
        kept = "".join(parts[:4]).strip()
        text = kept if kept else text[:max_chars]
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "。"
    return text.strip()


def fallback_explanation(title: str, context: Dict[str, Any]) -> str:
    metrics = context.get("metrics", {})
    fit = metrics.get("fit", {})
    point_outliers = metrics.get("point_outliers_removed", 0)
    channel_outliers = metrics.get("channel_outliers_removed", 0)
    linear_r2 = fit.get("linear_r2")
    log_r2 = fit.get("log10_r2")
    best = fit.get("best_fit_suggestion")
    slope_linear = fit.get("sensitivity_linear_per_ng_ml")
    slope_log = fit.get("sensitivity_log10_per_decade")

    lines = []
    if linear_r2 is not None and log_r2 is not None:
        lines.append(f"{title}：Linear R²={linear_r2:.4f}，Log10 R²={log_r2:.4f}，較建議使用 {best} 模型呈現靈敏度。")
    if slope_linear is not None and slope_log is not None:
        direction = "下降型反應" if float(slope_log) < 0 else "上升型反應"
        lines.append(f"線性斜率={float(slope_linear):.6g}，Log10 斜率={float(slope_log):.6g}，目前訊號屬於{direction}。")
    lines.append(f"段內離異點剔除 {point_outliers} 筆，跨 Channel 離異剔除 {channel_outliers} 筆。")
    lines.append("若要作為報告主圖，優先看 R² 較高的靈敏度圖，並同時確認 CV% 是否偏高。")
    return sanitize_llm_output("\n".join(lines))


def explain_with_llm(title: str, file_type: str, context: Dict[str, Any]) -> str:
    system = """
你是 cTnI BioFET 數據分析助理，請用繁體中文回答。
只針對數據、CSV 統計值、圖片趨勢做解釋。
禁止使用星號字元。
禁止使用 Markdown 粗體、標題符號或裝飾性符號。
不要寫背景知識，不要介紹 cTnI 原理，不要寫空泛前言。
每個檔案說明控制在 3 到 5 句，每句要短。
可以提到 R²、斜率、CV%、SEM、標準差、離群點、Channel 穩定性、訊號上升或下降。
若斜率為負，直接說明訊號隨濃度上升而下降，不要說是錯誤。
如果資料不足，直接說資料不足，不要猜測。
"""

    prompt = f"""
請精簡解釋此輸出檔案，只講數據重點。

檔案名稱：{title}
檔案類型：{file_type}

固定分析規則：
Channel 1 到 8 納入分析，Channel 9 排除。
Index 1 到 10 為原始溶液，11 到 20 為 0.1 ng/mL，21 到 30 為 0.5 ng/mL，31 到 40 為 1 ng/mL，41 到 50 為 5 ng/mL，51 到 60 為 10 ng/mL。
反應值為各濃度 mean signal 扣除原始溶液 mean signal。

可用數據：
{compact_json(context, max_chars=7000)}

輸出格式限制：
只輸出 3 到 5 句。
不要出現星號字元。
不要使用條列符號。
不要寫「這個檔案是在看什麼」這種標題。
不要講實驗背景或文獻背景。
"""
    ok, text = call_ollama(prompt, system=system)
    if ok:
        return sanitize_llm_output(text)
    return sanitize_llm_output(fallback_explanation(title, context) + f"\nOllama 狀態：{text}")


def dataframe_preview_for_llm(df: pd.DataFrame, max_rows: int = 12) -> Dict[str, Any]:
    numeric_summary: Dict[str, Any] = {}
    if not df.empty and df.select_dtypes(include=[np.number]).shape[1] > 0:
        numeric_summary = df.describe(include=[np.number]).replace({np.nan: None}).to_dict()
    return {
        "columns": list(df.columns),
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "head": df.head(max_rows).replace({np.nan: None}).to_dict(orient="records"),
        "numeric_summary": numeric_summary,
    }


def build_all_explanations(
    metadata: Dict[str, Any],
    metrics: Dict[str, Any],
    dataframes: Dict[str, pd.DataFrame],
    plot_infos: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, str], str]:
    base_context = {
        "metadata": metadata,
        "metrics": metrics,
        "fit": metrics.get("fit", {}),
    }
    explanations: Dict[str, str] = {}

    # CSV 說明
    for name, df in dataframes.items():
        context = dict(base_context)
        context["csv_preview"] = dataframe_preview_for_llm(df)
        explanations[name] = explain_with_llm(name, "CSV 統計表", context)

    # 圖片說明
    for name, info in plot_infos.items():
        context = dict(base_context)
        context["plot_description"] = info
        explanations[name] = explain_with_llm(name, "PNG 圖片", context)

    # 整體報告
    overall_prompt_context = dict(base_context)
    overall_prompt_context["csv_files"] = list(dataframes.keys())
    overall_prompt_context["plot_files"] = list(plot_infos.keys())
    overall_prompt_context["concentration_summary"] = dataframe_preview_for_llm(dataframes["ctni_concentration_summary.csv"], max_rows=20)

    overall = explain_with_llm("完整分析總結", "整合報告", overall_prompt_context)
    return explanations, overall


# =========================================================
# HTML 報告
# =========================================================

def md_to_html(text: str) -> str:
    """簡單將純文字轉 HTML；不額外使用 markdown 套件。"""
    escaped = (
        str(text).replace("*", "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    paragraphs = []
    for block in escaped.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        block = block.replace("\n", "<br>")
        paragraphs.append(f"<p>{block}</p>")
    return "\n".join(paragraphs)


def write_report_html(
    output_dir: Path,
    metadata: Dict[str, Any],
    metrics: Dict[str, Any],
    csv_files: List[Dict[str, Any]],
    plot_files: List[Dict[str, Any]],
    explanations: Dict[str, str],
    overall_explanation: str,
) -> Path:
    html_path = output_dir / "ctni_integrated_analysis_report.html"

    def table_rows(items):
        rows = []
        for item in items:
            rows.append(f"<tr><td>{item['name']}</td><td>{item.get('description','')}</td></tr>")
        return "\n".join(rows)

    image_sections = []
    for p in plot_files:
        name = p["name"]
        image_sections.append(f"""
        <section class="card">
          <h3>{name}</h3>
          <img src="plots/{name}" alt="{name}">
          <div class="explanation">{md_to_html(explanations.get(name, ''))}</div>
        </section>
        """)

    csv_sections = []
    for c in csv_files:
        name = c["name"]
        preview_html = c.get("preview_html", "")
        csv_sections.append(f"""
        <section class="card">
          <h3>{name}</h3>
          <div class="table-wrap">{preview_html}</div>
          <div class="explanation">{md_to_html(explanations.get(name, ''))}</div>
        </section>
        """)

    fit = metrics.get("fit", {})
    html = f"""
<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<title>cTnI BioFET 分析整合報告</title>
<style>
body {{ font-family: Arial, 'Microsoft JhengHei', sans-serif; margin: 0; background: #f5f7fb; color: #1f2937; }}
header {{ background: #111827; color: white; padding: 28px 42px; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 28px; }}
.card {{ background: white; border-radius: 14px; padding: 22px; margin-bottom: 22px; box-shadow: 0 4px 18px rgba(15,23,42,.08); }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }}
.metric {{ background: #eef2ff; border-radius: 12px; padding: 14px; }}
.metric .label {{ color: #4b5563; font-size: 13px; }}
.metric .value {{ font-size: 22px; font-weight: 700; margin-top: 6px; }}
img {{ width: 100%; max-width: 980px; border: 1px solid #e5e7eb; border-radius: 10px; background: white; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ border: 1px solid #e5e7eb; padding: 7px 9px; text-align: left; }}
th {{ background: #f3f4f6; }}
.table-wrap {{ overflow-x: auto; margin: 12px 0; }}
.explanation {{ border-left: 4px solid #6366f1; padding-left: 14px; line-height: 1.7; }}
code {{ background: #f3f4f6; padding: 2px 5px; border-radius: 4px; }}
.small {{ color: #6b7280; font-size: 13px; }}
</style>
</head>
<body>
<header>
  <h1>cTnI BioFET 單檔分析整合報告</h1>
  <p>Channel 1–8｜排除 Channel 9｜Index 1–60 等分濃度｜含精簡 LLM 說明</p>
</header>
<main>
  <section class="card">
    <h2>一、整體分析摘要</h2>
    <div class="grid">
      <div class="metric"><div class="label">分析訊號欄位</div><div class="value">{metadata.get('signal_column')}</div></div>
      <div class="metric"><div class="label">段內離異點</div><div class="value">{metrics.get('point_outliers_removed')}</div></div>
      <div class="metric"><div class="label">跨 Channel 離異</div><div class="value">{metrics.get('channel_outliers_removed')}</div></div>
      <div class="metric"><div class="label">建議擬合模型</div><div class="value">{fit.get('best_fit_suggestion')}</div></div>
      <div class="metric"><div class="label">Linear R²</div><div class="value">{fit.get('linear_r2')}</div></div>
      <div class="metric"><div class="label">Log10 R²</div><div class="value">{fit.get('log10_r2')}</div></div>
    </div>
    <div class="explanation">{md_to_html(overall_explanation)}</div>
  </section>

  <section class="card">
    <h2>二、輸出檔案清單</h2>
    <h3>CSV / TXT</h3>
    <table><thead><tr><th>檔案</th><th>用途</th></tr></thead><tbody>{table_rows(csv_files)}</tbody></table>
    <h3>圖片</h3>
    <table><thead><tr><th>檔案</th><th>用途</th></tr></thead><tbody>{table_rows(plot_files)}</tbody></table>
  </section>

  <h2>三、圖片結果與數據解讀</h2>
  {''.join(image_sections)}

  <h2>四、CSV 統計表與數據解讀</h2>
  {''.join(csv_sections)}

  <section class="card small">
    <h2>五、分析設定</h2>
    <pre>{compact_json(metadata, max_chars=12000)}</pre>
  </section>
</main>
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")
    return html_path


# =========================================================
# 主分析函式
# =========================================================

def analyze_uploaded_file(file_bytes: bytes, filename: str, run_id: Optional[str] = None) -> AnalysisResult:
    run_id = run_id or now_run_id()
    output_dir = RUNS_DIR / run_id
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    # 保存原始上傳檔
    upload_name = safe_filename(filename)
    (output_dir / upload_name).write_bytes(file_bytes)

    loaded = load_uploaded_file(file_bytes, filename)
    raw_df = loaded.dataframe
    signal_column = select_signal_column(raw_df)
    prepared_df, metadata = clean_and_prepare(raw_df, signal_column)
    metadata.update({
        "uploaded_filename": filename,
        "source_name": loaded.source_name,
        "source_member_in_zip": loaded.source_member,
        "output_dir": str(output_dir),
        "ollama_model": OLLAMA_MODEL,
    })

    if prepared_df.empty:
        raise ValueError("篩選 Channel 1~8 且 Index 1~60 後沒有可分析資料。")

    # 離群剔除與統計
    point_clean_df, point_outliers_df = remove_point_outliers(prepared_df)
    channel_summary_all = build_channel_segment_summary(point_clean_df)
    channel_clean_df, channel_outliers_df = remove_channel_outliers(channel_summary_all)
    conc_summary = build_concentration_summary(channel_clean_df)
    fit = fit_sensitivity(conc_summary)

    metrics = {
        "point_outliers_removed": int(len(point_outliers_df)),
        "channel_outliers_removed": int(len(channel_outliers_df)),
        "channels_used": CHANNELS_TO_USE,
        "channel9_excluded_rows": metadata.get("channel9_excluded_rows"),
        "n_rows_used_after_filter": int(len(prepared_df)),
        "signal_column": signal_column,
        "fit": fit,
    }

    # 輸出 CSV
    dataframes = {
        "ctni_concentration_summary.csv": conc_summary,
        "ctni_channel_segment_summary.csv": channel_summary_all,
        "ctni_point_outliers_removed.csv": point_outliers_df,
        "ctni_channel_outliers_removed.csv": channel_outliers_df,
        "ctni_fit_result.csv": pd.DataFrame([fit]),
        "ctni_cleaned_points_used.csv": point_clean_df,
    }
    for name, df in dataframes.items():
        df.to_csv(output_dir / name, index=False, encoding="utf-8-sig")

    # 輸出圖片
    plot_paths = {
        "raw_signal_by_index.png": plots_dir / "raw_signal_by_index.png",
        "sensitivity_curve_logx.png": plots_dir / "sensitivity_curve_logx.png",
        "sensitivity_curve_linearx.png": plots_dir / "sensitivity_curve_linearx.png",
        "individual_channel_response_curves.png": plots_dir / "individual_channel_response_curves.png",
        "cv_percent_by_concentration.png": plots_dir / "cv_percent_by_concentration.png",
    }
    save_raw_signal_plot(prepared_df, plot_paths["raw_signal_by_index.png"], signal_column)
    save_sensitivity_log_plot(conc_summary, fit, plot_paths["sensitivity_curve_logx.png"])
    save_sensitivity_linear_plot(conc_summary, fit, plot_paths["sensitivity_curve_linearx.png"])
    save_individual_channel_plot(channel_clean_df, plot_paths["individual_channel_response_curves.png"])
    save_cv_plot(conc_summary, plot_paths["cv_percent_by_concentration.png"])

    plot_infos = {
        "raw_signal_by_index.png": {
            "purpose": "呈現 Channel 1~8 在 Index 1~60 的原始訊號走勢，並觀察各濃度區段內是否穩定。",
            "x_axis": "Index",
            "y_axis": signal_column,
            "key_observation_hint": "若同一濃度區段內波動過大，代表量測尚未穩定或有突波。",
        },
        "sensitivity_curve_logx.png": {
            "purpose": "以 log10 濃度軸呈現 cTnI 靈敏度曲線，適合濃度跨倍率變化的生物感測資料。",
            "x_axis": "cTnI concentration, log scale",
            "y_axis": "response delta from raw solution",
            "fit_r2": fit.get("log10_r2"),
            "sensitivity": fit.get("sensitivity_log10_per_decade"),
        },
        "sensitivity_curve_linearx.png": {
            "purpose": "以線性濃度軸呈現 cTnI 靈敏度曲線，可檢查訊號是否與濃度呈線性關係。",
            "x_axis": "cTnI concentration, linear scale",
            "y_axis": "response delta from raw solution",
            "fit_r2": fit.get("linear_r2"),
            "sensitivity": fit.get("sensitivity_linear_per_ng_ml"),
        },
        "individual_channel_response_curves.png": {
            "purpose": "比較 Channel 1~8 各自的濃度反應曲線，用來判斷哪個 channel 偏移或不穩定。",
            "x_axis": "cTnI concentration, log scale",
            "y_axis": "channel response delta from raw solution",
        },
        "cv_percent_by_concentration.png": {
            "purpose": "呈現每個濃度在 Channel 之間的變異係數 CV%，用來判斷重複性與穩定性。",
            "x_axis": "segment / concentration",
            "y_axis": "CV (%) across channels",
        },
    }

    # LLM 說明
    explanations, overall_explanation = build_all_explanations(metadata, metrics, dataframes, plot_infos)

    # 輸出 TXT 詳細報告
    report_txt = output_dir / "llm_output_explanation_report.txt"
    with report_txt.open("w", encoding="utf-8") as f:
        f.write("cTnI BioFET 單檔分析精簡說明\n")
        f.write("=" * 80 + "\n\n")
        f.write("【整體分析】\n")
        f.write(overall_explanation + "\n\n")
        for name, text in explanations.items():
            f.write("=" * 80 + "\n")
            f.write(f"【{name}】\n")
            f.write(text + "\n\n")

    # CSV 檔案列表與 HTML preview
    csv_files = []
    descriptions = {
        "ctni_concentration_summary.csv": "每個濃度的平均訊號、標準差、SEM、CV%、相對原始溶液反應值。",
        "ctni_channel_segment_summary.csv": "每個 Channel 在每個濃度區段的統計結果，可看單一 channel 穩定性。",
        "ctni_point_outliers_removed.csv": "段內被剔除的離異點，通常代表突波或不穩定量測點。",
        "ctni_channel_outliers_removed.csv": "跨 Channel 被剔除的異常 channel 區段。",
        "ctni_fit_result.csv": "線性與 log10 靈敏度擬合結果、R²、LOD 估算。",
        "ctni_cleaned_points_used.csv": "剔除段內離群點後，實際用於統計的乾淨資料點。",
    }
    for name, df in dataframes.items():
        preview = df.head(15).to_html(index=False, classes="preview") if not df.empty else "<p>此檔案沒有資料列。</p>"
        csv_files.append({
            "name": name,
            "description": descriptions.get(name, "分析輸出檔案。"),
            "preview_html": preview,
            "download_path": name,
        })

    plot_files = []
    plot_desc = {k: v.get("purpose", "分析圖片。") for k, v in plot_infos.items()}
    for name in plot_paths:
        plot_files.append({
            "name": name,
            "description": plot_desc.get(name, "分析圖片。"),
            "download_path": f"plots/{name}",
        })

    text_files = [{
        "name": "llm_output_explanation_report.txt",
        "description": "LLM 對 CSV、圖片、整體結果的精簡數據說明。",
        "download_path": "llm_output_explanation_report.txt",
    }]

    # HTML 整合報告
    html_path = write_report_html(output_dir, metadata, metrics, csv_files, plot_files, explanations, overall_explanation)
    text_files.append({
        "name": html_path.name,
        "description": "可離線開啟的精簡 HTML 分析報告。",
        "download_path": html_path.name,
    })

    # 打包 ZIP
    zip_path = output_dir / "ctni_analysis_all_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in output_dir.rglob("*"):
            if path.is_file() and path.name != zip_path.name:
                zf.write(path, path.relative_to(output_dir))

    return AnalysisResult(
        run_id=run_id,
        output_dir=output_dir,
        metadata=metadata,
        metrics=metrics,
        csv_files=csv_files,
        plot_files=plot_files,
        text_files=text_files,
        explanations=explanations,
        overall_explanation=overall_explanation,
        zip_path=zip_path,
    )


# =========================================================
# 多檔（重複次數）合併分析
# =========================================================

def analyze_single_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """對單一檔案的 DataFrame 跑完整 per-file 流程，回傳該次的濃度反應摘要與擬合。"""
    signal_column = select_signal_column(df)
    prepared_df, _meta = clean_and_prepare(df, signal_column)
    if prepared_df.empty:
        raise ValueError("篩選 Channel 1~8 且 Index 1~60 後沒有可分析資料。")
    point_clean_df, point_outliers_df = remove_point_outliers(prepared_df)
    channel_summary_all = build_channel_segment_summary(point_clean_df)
    channel_clean_df, channel_outliers_df = remove_channel_outliers(channel_summary_all)
    conc_summary = build_concentration_summary(channel_clean_df)
    fit = fit_sensitivity(conc_summary)
    return {
        "signal_column": signal_column,
        "conc_summary": conc_summary,
        "n_rows_used": int(len(prepared_df)),
        "n_point_outliers": int(len(point_outliers_df)),
        "n_channel_outliers": int(len(channel_outliers_df)),
        "fit": fit,
    }


def collect_replicate_files_from_folder(folder: Path) -> List[Path]:
    """遞迴收集資料夾內的 CSV/Excel，排除檔名含 temp 的暫存檔與 ~$ 暫存檔。"""
    files: List[Path] = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".csv", ".xlsx", ".xls"):
            continue
        name = p.name
        if "temp" in name.lower():
            continue
        if name.startswith("~$"):
            continue
        files.append(p)
    return files


def build_replicate_combined_summary(per_rep: pd.DataFrame) -> pd.DataFrame:
    """把每一次（每檔）的濃度反應，跨次合併成平均、跨次標準差、SEM、CV%。"""
    rows = []
    for (seg_order, seg_label, conc), g in per_rep.groupby(
        ["segment_order", "segment_label", "concentration_ng_ml"], sort=True
    ):
        resp = g["mean_response_delta_from_raw"]
        sig = g["mean_signal"]
        n = int(len(g))
        std_resp = resp.std(ddof=1)
        std_sig = sig.std(ddof=1)
        mean_resp = resp.mean()
        mean_sig = sig.mean()
        rows.append({
            "segment_order": int(seg_order),
            "segment_label": seg_label,
            "concentration_ng_ml": float(conc),
            # 沿用 n_channels 欄名讓既有繪圖/擬合函式可直接重用，但此處意義是「重複次數」
            "n_channels": n,
            "n_replicates": n,
            "mean_signal": float(mean_sig),
            "std_signal_across_channels": float(std_sig) if not pd.isna(std_sig) else 0.0,
            "sem_signal_across_channels": float(std_sig / math.sqrt(n)) if n > 1 and not pd.isna(std_sig) else 0.0,
            "cv_percent_signal": float(abs(std_sig / mean_sig) * 100) if mean_sig != 0 and not pd.isna(std_sig) else 0.0,
            "mean_response_delta_from_raw": float(mean_resp),
            "std_response_delta_from_raw": float(std_resp) if not pd.isna(std_resp) else 0.0,
            "sem_response_delta_from_raw": float(std_resp / math.sqrt(n)) if n > 1 and not pd.isna(std_resp) else 0.0,
            "cv_percent_response": float(abs(std_resp / mean_resp) * 100) if mean_resp != 0 and not pd.isna(std_resp) else 0.0,
        })
    return pd.DataFrame(rows)


def save_replicate_overlay_plot(per_rep: pd.DataFrame, output_path: Path) -> None:
    """把每一次的反應曲線疊在一起，看次與次之間的分散程度。"""
    set_plot_style()
    plot_df = per_rep[per_rep["concentration_ng_ml"] > 0]
    n_rep = int(per_rep["replicate_index"].nunique())
    plt.figure(figsize=(9, 5.2))
    for _rep, g in plot_df.groupby("replicate_index"):
        g = g.sort_values("concentration_ng_ml")
        plt.plot(g["concentration_ng_ml"], g["mean_response_delta_from_raw"],
                 marker="o", linewidth=0.8, markersize=3, alpha=0.45)
    plt.xscale("log")
    plt.xlabel("cTnI concentration (ng/mL, log scale)")
    plt.ylabel("Response delta from raw solution")
    plt.title(f"All {n_rep} replicate response curves")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def build_replicate_explanations(
    metadata: Dict[str, Any],
    metrics: Dict[str, Any],
    dataframes: Dict[str, pd.DataFrame],
    plot_infos: Dict[str, Dict[str, Any]],
    combined_key: str,
) -> Tuple[Dict[str, str], str]:
    base_context = {"metadata": metadata, "metrics": metrics, "fit": metrics.get("fit", {})}
    explanations: Dict[str, str] = {}
    for name, df in dataframes.items():
        context = dict(base_context)
        context["csv_preview"] = dataframe_preview_for_llm(df)
        explanations[name] = explain_with_llm(name, "CSV 統計表", context)
    for name, info in plot_infos.items():
        context = dict(base_context)
        context["plot_description"] = info
        explanations[name] = explain_with_llm(name, "PNG 圖片", context)
    overall_context = dict(base_context)
    overall_context["combined_summary"] = dataframe_preview_for_llm(dataframes[combined_key], max_rows=12)
    overall_context["n_replicates"] = metadata.get("n_replicates")
    overall = explain_with_llm("多次重複合併分析總結", "整合報告", overall_context)
    return explanations, overall


def analyze_replicates(named_files: List[Tuple[bytes, str]], source_label: str,
                       run_id: Optional[str] = None) -> AnalysisResult:
    """把多個檔案當成同一條件的重複次數，合併成一份報告。"""
    run_id = run_id or now_run_id()
    output_dir = RUNS_DIR / run_id
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    per_rep_frames: List[pd.DataFrame] = []
    per_rep_fit_rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    signal_columns_used: List[str] = []
    total_point_outliers = 0
    total_channel_outliers = 0

    rep_index = 0
    for data, name in named_files:
        try:
            loaded = load_uploaded_file(data, name)
            res = analyze_single_dataframe(loaded.dataframe)
        except Exception as exc:
            skipped.append({"file": name, "error": str(exc)})
            continue
        rep_index += 1
        cs = res["conc_summary"].copy()
        cs.insert(0, "replicate_file", name)
        cs.insert(0, "replicate_index", rep_index)
        per_rep_frames.append(cs)
        f = res["fit"]
        per_rep_fit_rows.append({
            "replicate_index": rep_index,
            "replicate_file": name,
            "signal_column": res["signal_column"],
            "n_rows_used": res["n_rows_used"],
            "sensitivity_linear_per_ng_ml": f.get("sensitivity_linear_per_ng_ml"),
            "linear_r2": f.get("linear_r2"),
            "sensitivity_log10_per_decade": f.get("sensitivity_log10_per_decade"),
            "log10_r2": f.get("log10_r2"),
            "best_fit_suggestion": f.get("best_fit_suggestion"),
            "n_point_outliers": res["n_point_outliers"],
            "n_channel_outliers": res["n_channel_outliers"],
        })
        signal_columns_used.append(res["signal_column"])
        total_point_outliers += res["n_point_outliers"]
        total_channel_outliers += res["n_channel_outliers"]

    if not per_rep_frames:
        msg = "沒有任何檔案能成功分析。\n" + "\n".join(f"{s['file']}: {s['error']}" for s in skipped[:10])
        raise ValueError(msg)

    per_rep = pd.concat(per_rep_frames, ignore_index=True)
    combined = build_replicate_combined_summary(per_rep)
    fit = fit_sensitivity(combined)

    n_replicates = rep_index
    signal_col_main = max(set(signal_columns_used), key=signal_columns_used.count)

    metadata = {
        "uploaded_filename": source_label,
        "source_member_in_zip": None,
        "signal_column": signal_col_main,
        "ollama_model": OLLAMA_MODEL,
        "analysis_mode": "replicate_merge",
        "n_replicates": n_replicates,
        "n_skipped_files": len(skipped),
        "channels_used": CHANNELS_TO_USE,
        "index_range": [MIN_INDEX, MAX_INDEX],
        "segments": SEGMENTS,
        "output_dir": str(output_dir),
    }
    metrics = {
        "analysis_mode": "replicate_merge",
        "n_replicates": n_replicates,
        "n_skipped_files": len(skipped),
        "point_outliers_removed": total_point_outliers,
        "channel_outliers_removed": total_channel_outliers,
        "channel9_excluded_rows": "每檔各自排除",
        "signal_column": signal_col_main,
        "fit": fit,
    }

    # 輸出 CSV
    per_rep_fit_df = pd.DataFrame(per_rep_fit_rows)
    skipped_df = pd.DataFrame(skipped) if skipped else pd.DataFrame(columns=["file", "error"])
    combined_key = "ctni_combined_concentration_summary.csv"
    dataframes = {
        combined_key: combined,
        "ctni_per_replicate_concentration.csv": per_rep,
        "ctni_per_replicate_fit.csv": per_rep_fit_df,
        "ctni_combined_fit_result.csv": pd.DataFrame([fit]),
        "ctni_skipped_files.csv": skipped_df,
    }
    for name, df in dataframes.items():
        df.to_csv(output_dir / name, index=False, encoding="utf-8-sig")

    # 輸出圖片
    plot_paths = {
        "combined_sensitivity_logx.png": plots_dir / "combined_sensitivity_logx.png",
        "combined_sensitivity_linearx.png": plots_dir / "combined_sensitivity_linearx.png",
        "replicate_overlay_curves.png": plots_dir / "replicate_overlay_curves.png",
        "cv_percent_across_replicates.png": plots_dir / "cv_percent_across_replicates.png",
    }
    save_sensitivity_log_plot(combined, fit, plot_paths["combined_sensitivity_logx.png"])
    save_sensitivity_linear_plot(combined, fit, plot_paths["combined_sensitivity_linearx.png"])
    save_replicate_overlay_plot(per_rep, plot_paths["replicate_overlay_curves.png"])
    save_cv_plot(combined, plot_paths["cv_percent_across_replicates.png"])

    plot_infos = {
        "combined_sensitivity_logx.png": {
            "purpose": "以 log10 濃度軸呈現合併後的平均靈敏度曲線，誤差棒為跨次 SEM。",
            "x_axis": "cTnI concentration, log scale",
            "y_axis": "mean response delta from raw solution (across replicates)",
            "fit_r2": fit.get("log10_r2"),
            "sensitivity": fit.get("sensitivity_log10_per_decade"),
            "n_replicates": n_replicates,
        },
        "combined_sensitivity_linearx.png": {
            "purpose": "以線性濃度軸呈現合併後的平均靈敏度曲線，誤差棒為跨次 SEM。",
            "x_axis": "cTnI concentration, linear scale",
            "y_axis": "mean response delta from raw solution (across replicates)",
            "fit_r2": fit.get("linear_r2"),
            "sensitivity": fit.get("sensitivity_linear_per_ng_ml"),
            "n_replicates": n_replicates,
        },
        "replicate_overlay_curves.png": {
            "purpose": "每一次的反應曲線疊圖，用來看次與次之間的重現性與離群的那一次。",
            "x_axis": "cTnI concentration, log scale",
            "y_axis": "per-replicate response delta from raw solution",
            "n_replicates": n_replicates,
        },
        "cv_percent_across_replicates.png": {
            "purpose": "每個濃度跨次的變異係數 CV%，用來判斷哪個濃度重現性差。",
            "x_axis": "segment / concentration",
            "y_axis": "CV (%) across replicates",
        },
    }

    explanations, overall_explanation = build_replicate_explanations(
        metadata, metrics, dataframes, plot_infos, combined_key
    )

    # TXT 報告
    report_txt = output_dir / "llm_output_explanation_report.txt"
    with report_txt.open("w", encoding="utf-8") as fh:
        fh.write("cTnI BioFET 多次重複合併分析精簡說明\n")
        fh.write("=" * 80 + "\n\n")
        fh.write(f"合併重複次數：{n_replicates}　略過檔案：{len(skipped)}\n\n")
        fh.write("【整體分析】\n")
        fh.write(overall_explanation + "\n\n")
        for name, text in explanations.items():
            fh.write("=" * 80 + "\n")
            fh.write(f"【{name}】\n")
            fh.write(text + "\n\n")

    # CSV 清單與 preview
    descriptions = {
        combined_key: "跨次合併：每個濃度的平均反應、跨次標準差、SEM、CV%。報告主表。",
        "ctni_per_replicate_concentration.csv": "每一次（每檔）各自的濃度反應，含來源檔名，可追溯。",
        "ctni_per_replicate_fit.csv": "每一次各自的靈敏度斜率與 R²，可看哪一次擬合差或離群。",
        "ctni_combined_fit_result.csv": "用跨次平均反應做的線性與 log10 靈敏度擬合、R²、LOD。",
        "ctni_skipped_files.csv": "讀取或分析失敗而被略過的檔案與原因。",
    }
    csv_files = []
    for name, df in dataframes.items():
        preview = df.head(15).to_html(index=False, classes="preview") if not df.empty else "<p>此檔案沒有資料列。</p>"
        csv_files.append({
            "name": name,
            "description": descriptions.get(name, "分析輸出檔案。"),
            "preview_html": preview,
            "download_path": name,
        })

    plot_files = []
    plot_desc = {k: v.get("purpose", "分析圖片。") for k, v in plot_infos.items()}
    for name in plot_paths:
        plot_files.append({
            "name": name,
            "description": plot_desc.get(name, "分析圖片。"),
            "download_path": f"plots/{name}",
        })

    text_files = [{
        "name": "llm_output_explanation_report.txt",
        "description": "LLM 對合併結果的精簡數據說明。",
        "download_path": "llm_output_explanation_report.txt",
    }]

    html_path = write_report_html(output_dir, metadata, metrics, csv_files, plot_files, explanations, overall_explanation)
    text_files.append({
        "name": html_path.name,
        "description": "可離線開啟的精簡 HTML 分析報告。",
        "download_path": html_path.name,
    })

    # 打包 ZIP
    zip_path = output_dir / "ctni_analysis_all_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in output_dir.rglob("*"):
            if path.is_file() and path.name != zip_path.name:
                zf.write(path, path.relative_to(output_dir))

    return AnalysisResult(
        run_id=run_id,
        output_dir=output_dir,
        metadata=metadata,
        metrics=metrics,
        csv_files=csv_files,
        plot_files=plot_files,
        text_files=text_files,
        explanations=explanations,
        overall_explanation=overall_explanation,
        zip_path=zip_path,
    )


# =========================================================
# Flask 網站
# =========================================================

app = Flask(__name__)
app.secret_key = "ctni-biofet-local-secret"

INDEX_HTML = """
<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<title>cTnI BioFET 單檔分析網站</title>
<style>
body { font-family: Arial, 'Microsoft JhengHei', sans-serif; background: #f5f7fb; margin: 0; color: #1f2937; }
.container { max-width: 980px; margin: 0 auto; padding: 44px 24px; }
.hero { background: #111827; color: white; padding: 32px; border-radius: 18px; box-shadow: 0 8px 24px rgba(15,23,42,.18); }
.card { background: white; padding: 28px; border-radius: 16px; margin-top: 22px; box-shadow: 0 4px 18px rgba(15,23,42,.08); }
input[type=file] { width: 100%; padding: 16px; border: 2px dashed #9ca3af; border-radius: 12px; background: #f9fafb; }
button { background: #4f46e5; color: white; border: none; border-radius: 10px; padding: 13px 20px; font-size: 16px; cursor: pointer; }
button:hover { background: #4338ca; }
li { margin-bottom: 8px; }
.alert { background: #fee2e2; color: #991b1b; padding: 12px 16px; border-radius: 10px; }
.code { background: #f3f4f6; padding: 2px 6px; border-radius: 4px; font-family: Consolas, monospace; }
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <h1>cTnI BioFET 單檔分析網站</h1>
    <p>上傳單一 CSV / Excel / ZIP，系統會自動分析 Channel 1–8、剔除離群值、繪製靈敏圖，並用 Ollama LLM 精簡說明每個數據與圖片結果。</p>
  </div>

  {% with messages = get_flashed_messages() %}
    {% if messages %}
      <div class="card alert">
      {% for m in messages %}<div>{{ m }}</div>{% endfor %}
      </div>
    {% endif %}
  {% endwith %}

  <div class="card">
    <h2>單檔分析</h2>
    <p class="small">上傳單一 CSV / Excel / ZIP，分析這一次量測。</p>
    <form action="{{ url_for('analyze') }}" method="post" enctype="multipart/form-data">
      <input type="file" name="datafile" accept=".csv,.xlsx,.xls,.zip" required>
      <p><button type="submit">開始分析</button></p>
    </form>
  </div>

  <div class="card">
    <h2>資料夾批次合併分析（多次重複）</h2>
    <p class="small">輸入本機資料夾路徑，系統會遞迴讀取所有 CSV / Excel，<b>自動排除檔名含 temp 的暫存檔</b>，把剩下的每個檔當成同一條件的一次重複，合併成一份報告（每個濃度給跨次平均、跨次標準差 / SEM、一條平均靈敏度曲線）。</p>
    <form action="{{ url_for('analyze_folder') }}" method="post">
      <input type="text" name="folder_path" placeholder="例如 C:\\Users\\...\\AB0000000000" required
             style="width:100%; padding:14px; border:2px solid #9ca3af; border-radius:12px; font-family:Consolas,monospace;">
      <p><button type="submit">開始合併分析</button></p>
    </form>
  </div>

  <div class="card">
    <h2>固定分析設定</h2>
    <ul>
      <li>只分析 <span class="code">Channel 1~8</span>，排除 <span class="code">Channel 9</span></li>
      <li>Index 1~10：原始溶液</li>
      <li>Index 11~20：0.1 ng/mL</li>
      <li>Index 21~30：0.5 ng/mL</li>
      <li>Index 31~40：1 ng/mL</li>
      <li>Index 41~50：5 ng/mL</li>
      <li>Index 51~60：10 ng/mL</li>
      <li>預設 LLM 模型：<span class="code">{{ model }}</span></li>
    </ul>
  </div>
</div>
</body>
</html>
"""

RESULT_HTML = """
<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<title>cTnI BioFET 分析結果</title>
<style>
body { font-family: Arial, 'Microsoft JhengHei', sans-serif; background: #f5f7fb; margin: 0; color: #1f2937; }
header { background: #111827; color: white; padding: 28px 42px; }
main { max-width: 1180px; margin: 0 auto; padding: 28px; }
.card { background: white; border-radius: 14px; padding: 22px; margin-bottom: 22px; box-shadow: 0 4px 18px rgba(15,23,42,.08); }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }
.metric { background: #eef2ff; border-radius: 12px; padding: 14px; }
.metric .label { color: #4b5563; font-size: 13px; }
.metric .value { font-size: 22px; font-weight: 700; margin-top: 6px; word-break: break-word; }
img { width: 100%; max-width: 980px; border: 1px solid #e5e7eb; border-radius: 10px; background: white; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { border: 1px solid #e5e7eb; padding: 7px 9px; text-align: left; }
th { background: #f3f4f6; }
.table-wrap { overflow-x: auto; margin: 12px 0; }
.explanation { border-left: 4px solid #6366f1; padding-left: 14px; line-height: 1.7; }
.actions a { display: inline-block; background: #4f46e5; color: white; text-decoration: none; padding: 10px 14px; border-radius: 9px; margin: 4px 6px 4px 0; }
.small { color: #6b7280; font-size: 13px; }
pre { white-space: pre-wrap; }
</style>
</head>
<body>
<header>
  <h1>cTnI BioFET 分析結果</h1>
  <p>{{ metadata.uploaded_filename }}{% if metadata.source_member_in_zip %}｜ZIP 內檔案：{{ metadata.source_member_in_zip }}{% endif %}{% if metadata.n_replicates %}｜合併重複次數：{{ metadata.n_replicates }}{% if metadata.n_skipped_files %}（略過 {{ metadata.n_skipped_files }} 檔）{% endif %}{% endif %}</p>
</header>
<main>
  <section class="card actions">
    <a href="{{ url_for('index') }}">回到上傳頁</a>
    <a href="{{ url_for('download_file', run_id=run_id, filename='ctni_analysis_all_outputs.zip') }}">下載全部結果 ZIP</a>
    <a href="{{ url_for('download_file', run_id=run_id, filename='ctni_integrated_analysis_report.html') }}">下載 HTML 整合報告</a>
    <a href="{{ url_for('download_file', run_id=run_id, filename='llm_output_explanation_report.txt') }}">下載 LLM 文字報告</a>
  </section>

  <section class="card">
    <h2>整體摘要</h2>
    <div class="grid">
      <div class="metric"><div class="label">分析欄位</div><div class="value">{{ metadata.signal_column }}</div></div>
      <div class="metric"><div class="label">Channel 9 排除</div><div class="value">{{ metrics.channel9_excluded_rows }} 筆</div></div>
      <div class="metric"><div class="label">段內離異點</div><div class="value">{{ metrics.point_outliers_removed }} 筆</div></div>
      <div class="metric"><div class="label">跨 Channel 離異</div><div class="value">{{ metrics.channel_outliers_removed }} 筆</div></div>
      <div class="metric"><div class="label">Linear R²</div><div class="value">{{ metrics.fit.linear_r2 }}</div></div>
      <div class="metric"><div class="label">Log10 R²</div><div class="value">{{ metrics.fit.log10_r2 }}</div></div>
      <div class="metric"><div class="label">建議模型</div><div class="value">{{ metrics.fit.best_fit_suggestion }}</div></div>
      <div class="metric"><div class="label">LLM 模型</div><div class="value">{{ metadata.ollama_model }}</div></div>
    </div>
  </section>

  <section class="card">
    <h2>LLM 數據重點說明</h2>
    <div class="explanation">{{ overall_explanation | safe }}</div>
  </section>

  <h2>圖片結果與數據解讀</h2>
  {% for p in plot_files %}
  <section class="card">
    <h3>{{ p.name }}</h3>
    <p class="small">{{ p.description }}</p>
    <img src="{{ url_for('download_file', run_id=run_id, filename='plots/' ~ p.name) }}" alt="{{ p.name }}">
    <p class="actions"><a href="{{ url_for('download_file', run_id=run_id, filename='plots/' ~ p.name) }}">下載圖片</a></p>
    <div class="explanation">{{ explanations[p.name] | safe }}</div>
  </section>
  {% endfor %}

  <h2>CSV 統計表與數據解讀</h2>
  {% for c in csv_files %}
  <section class="card">
    <h3>{{ c.name }}</h3>
    <p class="small">{{ c.description }}</p>
    <p class="actions"><a href="{{ url_for('download_file', run_id=run_id, filename=c.name) }}">下載 CSV</a></p>
    <div class="table-wrap">{{ c.preview_html | safe }}</div>
    <div class="explanation">{{ explanations[c.name] | safe }}</div>
  </section>
  {% endfor %}

  <section class="card small">
    <h2>輸出資料夾</h2>
    <pre>{{ output_dir }}</pre>
  </section>
</main>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    return render_template_string(INDEX_HTML, model=OLLAMA_MODEL)


@app.route("/analyze", methods=["POST"])
def analyze():
    if "datafile" not in request.files:
        flash("沒有收到檔案。")
        return redirect(url_for("index"))

    f = request.files["datafile"]
    if not f or not f.filename:
        flash("請選擇一個檔案。")
        return redirect(url_for("index"))

    filename = f.filename
    file_bytes = f.read()
    try:
        result = analyze_uploaded_file(file_bytes, filename)
    except Exception as exc:
        flash(str(exc))
        return redirect(url_for("index"))

    # 轉成 HTML-safe 說明
    explanations_html = {k: md_to_html(v) for k, v in result.explanations.items()}
    overall_html = md_to_html(result.overall_explanation)

    return render_template_string(
        RESULT_HTML,
        run_id=result.run_id,
        output_dir=str(result.output_dir),
        metadata=result.metadata,
        metrics=result.metrics,
        csv_files=result.csv_files,
        plot_files=result.plot_files,
        text_files=result.text_files,
        explanations=explanations_html,
        overall_explanation=overall_html,
    )


@app.route("/analyze_folder", methods=["POST"])
def analyze_folder():
    folder_str = (request.form.get("folder_path") or "").strip().strip('"').strip("'")
    if not folder_str:
        flash("請輸入資料夾路徑。")
        return redirect(url_for("index"))

    folder = Path(folder_str)
    if not folder.exists() or not folder.is_dir():
        flash(f"找不到資料夾或不是資料夾：{folder_str}")
        return redirect(url_for("index"))

    files = collect_replicate_files_from_folder(folder)
    if not files:
        flash("資料夾內找不到可分析的 CSV / Excel（已排除含 temp 的暫存檔）。")
        return redirect(url_for("index"))

    named_files: List[Tuple[bytes, str]] = []
    for p in files:
        try:
            named_files.append((p.read_bytes(), str(p.relative_to(folder))))
        except Exception as exc:
            named_files.append((b"", f"{p.name}（讀取失敗：{exc}）"))

    try:
        result = analyze_replicates(named_files, source_label=folder.name)
    except Exception as exc:
        flash(str(exc))
        return redirect(url_for("index"))

    explanations_html = {k: md_to_html(v) for k, v in result.explanations.items()}
    overall_html = md_to_html(result.overall_explanation)

    return render_template_string(
        RESULT_HTML,
        run_id=result.run_id,
        output_dir=str(result.output_dir),
        metadata=result.metadata,
        metrics=result.metrics,
        csv_files=result.csv_files,
        plot_files=result.plot_files,
        text_files=result.text_files,
        explanations=explanations_html,
        overall_explanation=overall_html,
    )


@app.route("/download/<run_id>/<path:filename>", methods=["GET"])
def download_file(run_id: str, filename: str):
    # 防止路徑跳脫
    run_dir = (RUNS_DIR / run_id).resolve()
    target = (run_dir / filename).resolve()
    if not str(target).startswith(str(run_dir)):
        return "Invalid path", 400
    if not target.exists():
        return "File not found", 404
    return send_from_directory(run_dir, filename, as_attachment=False)


# =========================================================
# CLI 測試模式
# =========================================================

def cli_analyze(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    result = analyze_uploaded_file(path.read_bytes(), path.name)
    print("=" * 72)
    print("cTnI BioFET 分析完成")
    print("=" * 72)
    print(f"輸出資料夾：{result.output_dir}")
    print(f"全部結果 ZIP：{result.zip_path}")
    print(f"HTML 報告：{result.output_dir / 'ctni_integrated_analysis_report.html'}")
    print(f"LLM 文字報告：{result.output_dir / 'llm_output_explanation_report.txt'}")
    print("\n主要擬合結果：")
    for k, v in result.metrics.get("fit", {}).items():
        print(f"  {k}: {v}")


def cli_analyze_folder(folder: Path) -> None:
    if not folder.exists() or not folder.is_dir():
        raise NotADirectoryError(folder)
    files = collect_replicate_files_from_folder(folder)
    if not files:
        raise ValueError("資料夾內找不到可分析的 CSV / Excel（已排除含 temp 的暫存檔）。")
    named_files = [(p.read_bytes(), str(p.relative_to(folder))) for p in files]
    print(f"找到 {len(named_files)} 個非 temp 檔，開始合併分析…")
    result = analyze_replicates(named_files, source_label=folder.name)
    print("=" * 72)
    print("cTnI BioFET 多次重複合併分析完成")
    print("=" * 72)
    print(f"合併重複次數：{result.metadata.get('n_replicates')}　略過：{result.metadata.get('n_skipped_files')}")
    print(f"輸出資料夾：{result.output_dir}")
    print(f"全部結果 ZIP：{result.zip_path}")
    print(f"HTML 報告：{result.output_dir / 'ctni_integrated_analysis_report.html'}")
    print("\n合併擬合結果：")
    for k, v in result.metrics.get("fit", {}).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="cTnI BioFET 分析網站")
    parser.add_argument("--file", type=str, default=None, help="可選：不開網站，直接分析指定單一檔案")
    parser.add_argument("--folder", type=str, default=None, help="可選：不開網站，把資料夾內所有非 temp 檔合併分析")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    if args.folder:
        cli_analyze_folder(Path(args.folder))
    elif args.file:
        cli_analyze(Path(args.file))
    else:
        print("=" * 72)
        print("cTnI BioFET 單檔分析網站已啟動")
        print(f"請開啟：http://{args.host}:{args.port}")
        print(f"Ollama 模型：{OLLAMA_MODEL}")
        print("若 LLM 沒有啟動，仍會產生規則式備援報告。")
        print("=" * 72)
        app.run(host=args.host, port=args.port, debug=False)
