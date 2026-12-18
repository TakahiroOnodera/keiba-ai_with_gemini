"""公開出馬表 HTML パーサーおよびレート制限（礼儀正しいクロール間隔）付きフェッチャー。

UTF-8 / EUC-JP / Shift_JIS の自動文字コード判定に対応し、保存済みローカル HTML ファイルまたは
指定 URL から出走馬テーブルを抽出して正規化済み HorseEntry リストへ変換する。
"""

from __future__ import annotations

import html as html_lib
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol

from keiba_ai.data.kaggle_importer import parse_corner_outside_depths
from keiba_ai.data.repository import normalize_column_name, normalize_running_style
from keiba_ai.ml.exotic import format_combination_key
from keiba_ai.schemas import (
    HorseEntry,
    HorsePedigreeRecord,
    LiveDayRaceItem,
    MarketOddsRecord,
    RacePayoutRecord,
    RaceTelemetryRecord,
    RunningStyle,
)

JRA_VENUE_MAP: dict[str, str] = {
    "01": "札幌",
    "02": "函館",
    "03": "福島",
    "04": "新潟",
    "05": "東京",
    "06": "中山",
    "07": "中京",
    "08": "京都",
    "09": "阪神",
    "10": "小倉",
}

_VENUE_NAME_PATTERN = re.compile(r"(東京|中山|京都|阪神|中京|新潟|福島|小倉|札幌|函館)")
_FLEX_COURSE_PATTERN = re.compile(r"([芝ダ障])(?:芝|ダート|ダ|[右左直内外線襷\s・])*?(\d{3,4})\s*m")
_COND_PATTERN = re.compile(r"(?:馬場|芝|ダート|ダ)\s*[:：]?\s*(良|稍重|稍|重|不良)")
_BODY_WEIGHT_PATTERN = re.compile(r"(\d{3})\s*(?:\(([+-]?\d+)\))?")
_RACE_TIME_PATTERN = re.compile(r"^(?:(\d+):)?(\d{1,2}(?:\.\d+)?)$")
_LAP_SEQ_PATTERN = re.compile(r"\d{1,2}\.\d(?:\s*-\s*\d{1,2}\.\d){4,}")

# 競走格コード (0..7) ごとのスピード指数クラス補正オフセット
CLASS_SPEED_OFFSETS: dict[int, float] = {
    0: -4.0,  # 新馬・未勝利
    1: -2.0,  # 1勝クラス (500万下)
    2: 0.0,  # 2勝クラス (1000万下・基準)
    3: 1.5,  # 3勝クラス (1600万下)
    4: 3.0,  # オープン・リステッド
    5: 4.5,  # G3・重賞
    6: 6.0,  # G2
    7: 8.0,  # G1
}

_BET_TYPE_HORSES_COUNT: dict[str, int] = {
    "単勝": 1,
    "複勝": 1,
    "枠連": 2,
    "馬連": 2,
    "ワイド": 2,
    "馬単": 2,
    "三連複": 3,
    "三連単": 3,
}


class CrawlCircuitBreakerError(RuntimeError):
    """対象サイトのレート制限 (429)・アクセス拒否 (403)・CAPTCHA 検知時に即座に停止する例外。"""


def infer_race_class_code(meta_and_title: str) -> int:
    """レース名・条件テキストから競走格コード (0:新馬/未勝利 〜 7:G1) を推定する。"""
    txt = meta_and_title.upper()
    if any(tok in txt for tok in ("(G1)", "（G1）", "(GI)", "（GI）", "GⅠ")):
        return 7
    if any(tok in txt for tok in ("(G2)", "（G2）", "(GII)", "（GII）", "GⅡ")):
        return 6
    if any(tok in txt for tok in ("(G3)", "（G3）", "(GIII)", "（GIII）", "GⅢ", "重賞")):
        return 5
    if any(tok in txt for tok in ("オープン", "OP", "リステッド", "(L)", "（L）")):
        return 4
    if "3勝" in txt or "1600万" in txt:
        return 3
    if "2勝" in txt or "1000万" in txt:
        return 2
    if "1勝" in txt or "500万" in txt:
        return 1
    if "未勝利" in txt or "新馬" in txt:
        return 0
    return 2


def extract_normalized_course(
    meta_text: str,
    default_course: str = "芝2000m",
    venue_hint: str = "",
) -> tuple[str, int, bool]:
    """条件テキストから正規化コース名（例: '東京芝1800m'）・距離(m)・障害フラグを抽出する。"""
    is_obstacle = "障害" in meta_text or bool(re.search(r"障[芝ダ\d\s]", meta_text))
    venue_match = _VENUE_NAME_PATTERN.search(meta_text)
    venue = venue_hint or (venue_match.group(1) if venue_match else "")

    c_match = _FLEX_COURSE_PATTERN.search(meta_text)
    if c_match:
        surf = c_match.group(1)
        dist = int(c_match.group(2))
        if surf == "障":
            is_obstacle = True
        return f"{venue}{surf}{dist}m", dist, is_obstacle

    d_match = re.search(r"(\d{3,4})\s*m", default_course)
    fallback_dist = int(d_match.group(1)) if d_match else 2000
    course_str = (
        f"{venue}{default_course}"
        if (venue and not _VENUE_NAME_PATTERN.search(default_course))
        else default_course
    )
    return course_str, fallback_dist, is_obstacle


def parse_kaisai_dates_from_calendar_html(html_text: str) -> list[str]:
    """月間カレンダー HTML から JRA 開催日 (YYYYMMDD) の昇順ユニーク一覧を抽出する。"""
    dates: set[str] = set()
    for m in re.finditer(r"kaisai_date=(\d{8})", html_text):
        dates.add(m.group(1))
    for m in re.finditer(r"/race/list/(\d{8})/?", html_text):
        dates.add(m.group(1))
    return sorted(dates)


def normalize_jra_site_race_id(site_race_id: str, kaisai_date: str) -> str | None:
    """サイト固有12桁ID (YYYY+場2+回2+日2+R2) を時系列正規化ID (YYYYMMDD+場2+R2) へ変換する。

    地方競馬・海外競馬（場コード 01..10 以外）は自動的に None として除外する。
    """
    sid = site_race_id.strip()
    kdt = kaisai_date.strip().replace("-", "")
    if len(sid) != 12 or not sid.isdigit() or len(kdt) != 8 or not kdt.isdigit():
        return None
    venue_code = sid[4:6]
    race_no = sid[10:12]
    if venue_code not in JRA_VENUE_MAP:
        return None
    if not (1 <= int(race_no) <= 12):
        return None
    return f"{kdt}{venue_code}{race_no}"


def parse_race_ids_from_list_html(html_text: str, kaisai_date: str) -> list[tuple[str, str]]:
    """開催日レース一覧 HTML から JRA の (site_race_id, norm_race_id) ペア一覧を抽出する。"""
    found: dict[str, str] = {}
    candidates = [
        *(m.group(1) for m in re.finditer(r"race_id=(\d{12})", html_text)),
        *(m.group(1) for m in re.finditer(r"/race/(\d{12})/?", html_text)),
    ]
    for sid in candidates:
        norm_id = normalize_jra_site_race_id(sid, kaisai_date)
        if norm_id is not None and sid not in found:
            found[sid] = norm_id
    return sorted(found.items(), key=lambda pair: pair[1])


def decode_race_html(raw_bytes: bytes) -> str:
    """国内競馬サイト特有の EUC-JP / CP932 / UTF-8 バイト列を自動判別してデコードする。"""
    for encoding in ("utf-8-sig", "euc_jp", "cp932"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


class _ShutubaTableHTMLParser(HTMLParser):
    """出馬表ページのタイトル・レース条件・テーブル行を抽出する軽量 HTML パーサー。"""

    def __init__(self) -> None:
        super().__init__()
        self.race_name: str = ""
        self.race_meta_texts: list[str] = []
        self.tables: list[list[list[str]]] = []
        self.multiline_tables: list[list[list[str]]] = []

        self._in_race_name = False
        self._in_data_intro = False
        self._in_race_meta = False
        self._in_table = False
        self._in_row = False
        self._in_cell = False

        self._current_table: list[list[str]] = []
        self._current_ml_table: list[list[str]] = []
        self._current_row: list[str] = []
        self._current_ml_row: list[str] = []
        self._current_cell_parts: list[str] = []
        self._current_ml_cell_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls_tokens = set(attr_map.get("class", "").split())

        if tag == "div" and ("data_intro" in cls_tokens or "RaceList_Item02" in cls_tokens):
            self._in_data_intro = True
        if (
            tag in ("h1", "div", "span") and ("RaceName" in cls_tokens or "racename" in cls_tokens)
        ) or (tag == "h1" and self._in_data_intro):
            self._in_race_name = True
        elif tag in ("div", "p", "span", "dd") and (
            "RaceData01" in cls_tokens
            or "RaceData02" in cls_tokens
            or "racedata" in cls_tokens
            or self._in_data_intro
        ):
            self._in_race_meta = True
        elif tag == "table":
            self._in_table = True
            self._current_table = []
            self._current_ml_table = []
        elif tag == "tr" and self._in_table:
            self._in_row = True
            self._current_row = []
            self._current_ml_row = []
        elif tag in ("th", "td") and self._in_row:
            self._in_cell = True
            self._current_cell_parts = []
            self._current_ml_cell_parts = []
        elif tag in ("br", "li", "div", "p", "ul") and self._in_cell:
            self._current_ml_cell_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "div" and self._in_data_intro:
            self._in_data_intro = False
        if tag in ("h1", "div", "span") and self._in_race_name:
            self._in_race_name = False
        elif tag in ("div", "p", "span", "dd") and self._in_race_meta:
            self._in_race_meta = False
        elif tag in ("li", "div", "p", "ul") and self._in_cell:
            self._current_ml_cell_parts.append("\n")
        elif tag in ("th", "td") and self._in_cell:
            cell_text = re.sub(r"\s+", " ", "".join(self._current_cell_parts)).strip()
            raw_ml = "".join(self._current_ml_cell_parts)
            ml_lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in raw_ml.split("\n")]
            ml_text = "\n".join(ln for ln in ml_lines if ln)
            self._current_row.append(cell_text)
            self._current_ml_row.append(ml_text)
            self._in_cell = False
        elif tag == "tr" and self._in_row:
            if any(self._current_row):
                self._current_table.append(self._current_row)
                self._current_ml_table.append(self._current_ml_row)
            self._in_row = False
        elif tag == "table" and self._in_table:
            if self._current_table:
                self.tables.append(self._current_table)
                self.multiline_tables.append(self._current_ml_table)
            self._in_table = False

    def handle_data(self, data: str) -> None:
        if self._in_race_name:
            cleaned = data.strip()
            if cleaned and not self.race_name:
                self.race_name = cleaned
        if self._in_race_meta:
            cleaned = data.strip()
            if cleaned:
                self.race_meta_texts.append(cleaned)
        if self._in_cell:
            self._current_cell_parts.append(data)
            self._current_ml_cell_parts.append(data)


def _extract_float(text: str, default: float) -> float:
    match = re.search(r"\d+(?:\.\d+)?", text.replace(",", ""))
    return float(match.group(0)) if match else default


def _clean_trainer_name(raw_text: str) -> str:
    """厩舎表記（例: '[西]中内田充正', '栗東 池添'）から所属記号を除いた調教師名を返す。"""
    cleaned = re.sub(r"^(?:\[?[東西地外]\]?|美浦|栗東|地方|海外)[\s・]*", "", raw_text.strip())
    return re.sub(r"\s+", "", cleaned)


def _clean_sex_age(raw_text: str) -> str:
    """性齢セル文字列（例: '牡 3', '牝4'）から正規化性齢（'牡3' 等）を抽出する。"""
    m = re.search(r"([牡牝セ騸])\s*(\d{1,2})", raw_text)
    if not m:
        return ""
    sex = "セ" if m.group(1) == "騸" else m.group(1)
    return f"{sex}{int(m.group(2))}"


def parse_shutuba_html(
    html_text: str,
    race_id: str,
    default_race_name: str = "取得レース",
    default_course: str = "芝2000m",
    default_condition: str = "良",
    allow_unnumbered_predraw: bool = False,
) -> list[HorseEntry]:
    """出馬表 HTML テキストから HorseEntry リストを抽出・正規化する。"""
    parser = _ShutubaTableHTMLParser()
    parser.feed(html_text)

    race_name = parser.race_name or default_race_name
    meta_joined = " ".join(parser.race_meta_texts) or html_text
    venue_hint = JRA_VENUE_MAP.get(race_id[8:10], "") if len(race_id) == 12 else ""
    course, _, _ = extract_normalized_course(
        meta_joined,
        default_course=default_course,
        venue_hint=venue_hint,
    )

    cond_match = _COND_PATTERN.search(meta_joined)
    raw_cond = cond_match.group(1) if cond_match else default_condition
    track_condition = "稍重" if raw_cond == "稍" else raw_cond

    target_headers: list[str] | None = None
    target_rows: list[list[str]] = []

    for table in parser.tables:
        for idx, row in enumerate(table):
            normalized_cols = [normalize_column_name(col.replace(" ", "")) for col in row]
            if "horse_number" in normalized_cols and "horse_name" in normalized_cols:
                target_headers = normalized_cols
                target_rows = table[idx + 1 :]
                break
        if target_headers is not None:
            break

    if target_headers is None:
        raise ValueError("HTML 内に馬番・馬名を含む有効な出馬表テーブルが見つかりませんでした。")

    has_explicit_speed = "speed_index" in target_headers
    has_explicit_last3f = "last_3f_avg" in target_headers

    entries: list[HorseEntry] = []
    seq_horse_no = 1
    for row in target_rows:
        if len(row) < len(target_headers):
            padded = [*row, *([""] * (len(target_headers) - len(row)))]
        else:
            padded = row[: len(target_headers)]

        row_map = dict(zip(target_headers, padded, strict=True))
        raw_num = row_map.get("horse_number", "").strip()
        horse_name_tok = row_map.get("horse_name", "").strip()
        if raw_num.isdigit():
            horse_no = int(raw_num)
        elif allow_unnumbered_predraw and horse_name_tok:
            horse_no = seq_horse_no
            seq_horse_no += 1
        else:
            continue

        raw_bracket = row_map.get("bracket_number", "").strip()
        bracket_val = (
            int(raw_bracket) if (raw_bracket.isdigit() and 1 <= int(raw_bracket) <= 8) else 0
        )

        hw_val = 470.0
        hwd_val = 0.0
        bw_match = _BODY_WEIGHT_PATTERN.search(row_map.get("horse_weight", ""))
        if bw_match:
            parsed_hw = float(bw_match.group(1))
            if 330.0 <= parsed_hw <= 660.0:
                hw_val = parsed_hw
            if bw_match.group(2) is not None:
                hwd_val = min(max(float(bw_match.group(2)), -50.0), 50.0)

        odds_val = _extract_float(row_map.get("odds", ""), 10.0)
        odds_val = max(odds_val, 1.1)
        weight_val = _extract_float(row_map.get("weight_carried", ""), 57.0)
        last3f_val = (
            _extract_float(row_map.get("last_3f_avg", ""), 35.5) if has_explicit_last3f else 35.5
        )
        speed_val = (
            _extract_float(row_map.get("speed_index", ""), 88.0) if has_explicit_speed else 88.0
        )

        raw_style = row_map.get("running_style", "").strip() or "stalk"
        style_val = normalize_running_style(raw_style)
        if style_val not in ("escape", "lead", "stalk", "closer"):
            style_val = "stalk"

        raw_pos = row_map.get("finish_position", "").strip()
        finish_pos = int(raw_pos) if raw_pos.isdigit() else None
        raw_jockey = re.sub(r"^[▲△☆◇★\s]+", "", row_map.get("jockey_name", "").strip())
        clean_trainer = _clean_trainer_name(row_map.get("trainer_name", ""))
        clean_sa = _clean_sex_age(row_map.get("sex_age", ""))

        entries.append(
            HorseEntry(
                race_id=race_id,
                race_name=race_name,
                course=course,
                track_condition=track_condition,
                bracket_number=bracket_val,
                horse_number=horse_no,
                horse_name=horse_name_tok,
                jockey_name=raw_jockey or "未定",
                trainer_name=clean_trainer,
                sex_age=clean_sa,
                weight_carried=weight_val,
                odds=odds_val,
                horse_weight=hw_val,
                horse_weight_diff=hwd_val,
                last_3f_avg=last3f_val,
                speed_index=speed_val,
                running_style=RunningStyle(style_val),
                qualitative_note=row_map.get("qualitative_note", "").strip(),
                finish_position=finish_pos,
            )
        )

    if not entries:
        raise ValueError("出馬表テーブルから有効な出走馬行を1件も抽出できませんでした。")

    return entries


def parse_shutuba_html_file(html_path: Path, race_id: str) -> list[HorseEntry]:
    """ローカルに保存された出馬表 HTML ファイルを読み込み HorseEntry リストへ変換する。"""
    raw_bytes = html_path.read_bytes()
    html_text = decode_race_html(raw_bytes)
    return parse_shutuba_html(html_text=html_text, race_id=race_id)


def _parse_finish_seconds(raw_time: str) -> float | None:
    match = _RACE_TIME_PATTERN.match(raw_time.strip())
    if not match:
        return None
    mins = float(match.group(1)) if match.group(1) else 0.0
    secs = float(match.group(2))
    return mins * 60.0 + secs


def _parse_passing_positions(raw_passing: str) -> list[int]:
    return [int(tok) for tok in re.findall(r"\d+", raw_passing) if 1 <= int(tok) <= 18]


@dataclass(frozen=True)
class _ParsedResultRow:
    rmap: dict[str, str]
    pos: int
    num: int
    sec: float | None
    last3f: float
    pass_list: list[int]


def parse_race_result_html(
    html_text: str,
    race_id: str,
    default_race_name: str = "確定結果レース",
    default_course: str = "芝2000m",
    default_condition: str = "良",
) -> list[HorseEntry]:
    """確定済みレース結果 HTML から実績スピード指数・上がり優位つき HorseEntry を生成する。

    Kaggle 2021年以降（2024〜2026年等）の最新レース結果を DuckDB へ追記し、
    Feature Store の現役馬プロファイルを最新化するために使用する。
    """
    parser = _ShutubaTableHTMLParser()
    parser.feed(html_text)

    race_name = parser.race_name or default_race_name
    meta_joined = " ".join(parser.race_meta_texts) or html_text
    venue_hint = JRA_VENUE_MAP.get(race_id[8:10], "") if len(race_id) == 12 else ""
    course, _, _ = extract_normalized_course(
        meta_joined,
        default_course=default_course,
        venue_hint=venue_hint,
    )
    cond_match = _COND_PATTERN.search(meta_joined)
    raw_cond = cond_match.group(1) if cond_match else default_condition
    track_condition = "稍重" if raw_cond == "稍" else raw_cond

    result_aliases = {
        "タイム": "finish_time",
        "走破タイム": "finish_time",
        "上り": "this_last3f",
        "上がり": "this_last3f",
        "通過": "passing_order",
        "通過順": "passing_order",
        "コーナー通過順": "passing_order",
    }

    target_headers: list[str] | None = None
    target_rows: list[list[str]] = []
    for table in parser.tables:
        for idx, row in enumerate(table):
            cols = [
                result_aliases.get(
                    col.replace(" ", "").strip(),
                    normalize_column_name(col.replace(" ", "")),
                )
                for col in row
            ]
            if "finish_position" in cols and "horse_number" in cols and "horse_name" in cols:
                target_headers = cols
                target_rows = table[idx + 1 :]
                break
        if target_headers is not None:
            break

    if target_headers is None:
        raise ValueError("HTML 内に着順・馬番・馬名を含む確定結果テーブルが見つかりませんでした。")

    parsed_rows: list[_ParsedResultRow] = []
    for row in target_rows:
        padded = (
            [*row, *([""] * (len(target_headers) - len(row)))]
            if len(row) < len(target_headers)
            else row[: len(target_headers)]
        )
        rmap = dict(zip(target_headers, padded, strict=True))
        raw_pos = rmap.get("finish_position", "").strip()
        raw_num = rmap.get("horse_number", "").strip()
        if not raw_pos.isdigit() or not raw_num.isdigit():
            continue
        pos_val = int(raw_pos)
        num_val = int(raw_num)
        if not (1 <= pos_val <= 18 and 1 <= num_val <= 18):
            continue

        sec_val = _parse_finish_seconds(rmap.get("finish_time", ""))
        raw_3f = _extract_float(
            rmap.get("this_last3f", "") or rmap.get("last_3f_avg", ""),
            35.0,
        )
        clean_3f = min(max(raw_3f, 31.0), 44.5)
        pass_list = _parse_passing_positions(rmap.get("passing_order", ""))

        parsed_rows.append(
            _ParsedResultRow(
                rmap=rmap,
                pos=pos_val,
                num=num_val,
                sec=sec_val,
                last3f=clean_3f,
                pass_list=pass_list,
            )
        )

    if not parsed_rows:
        raise ValueError("確定結果テーブルから有効な完走馬行を抽出できませんでした。")

    head_count = len(parsed_rows)
    valid_secs = [r.sec for r in parsed_rows if r.sec is not None]
    mean_sec = (sum(valid_secs) / len(valid_secs)) if valid_secs else None
    top3_3fs = [r.last3f for r in parsed_rows if r.pos <= 3]
    ref_race_3f = (sum(top3_3fs) / len(top3_3fs)) + 0.4 if top3_3fs else 35.2

    entries: list[HorseEntry] = []
    for rec in parsed_rows:
        rmap = rec.rmap
        pos_val = rec.pos
        num_val = rec.num
        sec_val = rec.sec
        last3f_val = rec.last3f
        pass_list = rec.pass_list

        if isinstance(sec_val, float) and mean_sec is not None:
            raw_fig = (
                95.0
                + (mean_sec - sec_val) * 5.5
                - ((pos_val - 1.0) / max(head_count - 1, 1)) * 12.0
            )
            speed_val = round(min(max(raw_fig, 50.0), 130.0), 2)
        else:
            pct = (head_count - pos_val) / max(head_count - 1, 1)
            speed_val = round(78.0 + 30.0 * pct, 2)

        if pass_list:
            first_pos_ratio = pass_list[0] / max(head_count, 1)
            c34_pos = pass_list[-1]
            corner_gain = round((c34_pos - pos_val) / max(head_count - 1, 1), 4)
            if first_pos_ratio <= 0.18:
                style_str = "escape"
            elif first_pos_ratio <= 0.42:
                style_str = "lead"
            elif first_pos_ratio <= 0.72:
                style_str = "stalk"
            else:
                style_str = "closer"
        else:
            corner_gain = 0.0
            raw_st = normalize_running_style(str(rmap.get("running_style", "stalk")))
            style_str = raw_st if raw_st in ("escape", "lead", "stalk", "closer") else "stalk"

        raw_bracket = str(rmap.get("bracket_number", "")).strip()
        bracket_val = (
            int(raw_bracket) if (raw_bracket.isdigit() and 1 <= int(raw_bracket) <= 8) else 0
        )

        hw_val = 470.0
        hwd_val = 0.0
        bw_match = _BODY_WEIGHT_PATTERN.search(str(rmap.get("horse_weight", "")))
        if bw_match:
            parsed_hw = float(bw_match.group(1))
            if 330.0 <= parsed_hw <= 660.0:
                hw_val = parsed_hw
            if bw_match.group(2) is not None:
                hwd_val = min(max(float(bw_match.group(2)), -50.0), 50.0)

        odds_val = max(_extract_float(str(rmap.get("odds", "")), 10.0), 1.0)
        weight_val = _extract_float(str(rmap.get("weight_carried", "")), 57.0)
        closing_kick = round(min(max(ref_race_3f - last3f_val, -5.0), 5.0), 3)
        raw_jockey = re.sub(r"^[▲△☆◇★\s]+", "", str(rmap.get("jockey_name", "")).strip())
        clean_trainer = _clean_trainer_name(str(rmap.get("trainer_name", "")))
        clean_sa = _clean_sex_age(str(rmap.get("sex_age", "")))

        entries.append(
            HorseEntry(
                race_id=race_id,
                race_name=race_name,
                course=course,
                track_condition=track_condition,
                bracket_number=bracket_val,
                horse_number=num_val,
                horse_name=str(rmap.get("horse_name", "")).strip(),
                jockey_name=raw_jockey or "不明",
                trainer_name=clean_trainer,
                sex_age=clean_sa,
                weight_carried=weight_val,
                odds=odds_val,
                horse_weight=hw_val,
                horse_weight_diff=hwd_val,
                last_3f_avg=round(last3f_val, 2),
                speed_index=speed_val,
                running_style=RunningStyle(style_str),
                qualitative_note=str(rmap.get("qualitative_note", "")).strip(),
                finish_position=pos_val,
                closing_kick_index=closing_kick,
                corner_gain_index=corner_gain,
            )
        )

    return sorted(entries, key=lambda e: e.horse_number)


def parse_race_result_html_file(html_path: Path, race_id: str) -> list[HorseEntry]:
    """ローカルに保存された確定結果 HTML ファイルを読み込み HorseEntry リストへ変換する。"""
    raw_bytes = html_path.read_bytes()
    html_text = decode_race_html(raw_bytes)
    return parse_race_result_html(html_text=html_text, race_id=race_id)


@dataclass(frozen=True)
class ParsedFullRaceResult:
    """クローラー用のゼロリーク分離済み確定結果（事前シェル出走表・事後テレメトリ・全7券種払戻）。"""

    race_id: str
    race_name: str
    course: str
    track_condition: str
    is_obstacle: bool
    race_class_code: int
    distance_m: int
    race_pace_diff: float | None
    pre_race_entries: list[HorseEntry]
    telemetry: list[RaceTelemetryRecord]
    payouts: list[RacePayoutRecord]


def _extract_lap_pace_and_outside_depths(
    tables: list[list[list[str]]],
) -> tuple[float | None, float | None, dict[int, int]]:
    """ラップタイム表・コーナー通過順表から (後半3F, ペース差, 外回し深度) を抽出する。"""
    race_last3f: float | None = None
    race_pace_diff: float | None = None
    outside_depths: dict[int, int] = {}

    for table in tables:
        for row in table:
            joined = " ".join(row)
            if race_pace_diff is None and (
                "ラップ" in joined or "ペース" in joined or "-" in joined
            ):
                lap_match = _LAP_SEQ_PATTERN.search(joined)
                if lap_match:
                    laps = [float(x.strip()) for x in lap_match.group(0).split("-")]
                    if len(laps) >= 5 and all(4.0 <= v <= 18.0 for v in laps):
                        last3f = sum(laps[-3:])
                        # 奇数100m距離（初手100m ≒ 7.0秒）は先頭3区間=500mのため 1.2倍で600m換算
                        first3f = sum(laps[:3]) * 1.2 if (4.0 < laps[0] < 9.5) else sum(laps[:3])
                        race_last3f = round(last3f, 2)
                        race_pace_diff = round(first3f - last3f, 3)

            if len(row) >= 2 and any(k in row[0] for k in ("3コーナー", "4コーナー", "3角", "4角")):
                parsed_d = parse_corner_outside_depths(row[1])
                for h_num, depth in parsed_d.items():
                    outside_depths[h_num] = max(outside_depths.get(h_num, 0), depth)

    return race_last3f, race_pace_diff, outside_depths


def parse_race_payouts_from_multiline_tables(
    multiline_tables: list[list[list[str]]],
    race_id: str,
) -> list[RacePayoutRecord]:
    """複数行セル保持テーブル群から JRA 全券種（複勝・ワイド複数行対応）払戻を抽出する。"""
    deduped: dict[tuple[str, str], RacePayoutRecord] = {}
    for table in multiline_tables:
        for row in table:
            if len(row) < 3:
                continue
            bet_label = row[0].replace(" ", "").strip()
            if bet_label == "3連複":
                bet_label = "三連複"
            elif bet_label == "3連単":
                bet_label = "三連単"
            if bet_label not in _BET_TYPE_HORSES_COUNT:
                continue

            k_horses = _BET_TYPE_HORSES_COUNT[bet_label]
            combo_cell = row[1]
            payout_cell = row[2]
            pop_cell = row[3] if len(row) >= 4 else ""

            payout_vals: list[int] = []
            for line in payout_cell.split("\n"):
                m_yen = re.search(r"(\d[\d,]*)", line)
                if m_yen:
                    val = int(m_yen.group(1).replace(",", ""))
                    if val >= 100:
                        payout_vals.append(val)
            if not payout_vals:
                continue

            pop_vals: list[int | None] = []
            for line in pop_cell.split("\n"):
                m_pop = re.search(r"(\d+)", line)
                pop_vals.append(int(m_pop.group(1)) if m_pop else None)
            while len(pop_vals) < len(payout_vals):
                pop_vals.append(None)

            combo_lines = [ln.strip() for ln in combo_cell.split("\n") if ln.strip()]
            line_num_lists = [
                [int(x) for x in re.findall(r"\d+", ln) if 1 <= int(x) <= 18] for ln in combo_lines
            ]

            slot_combos: list[list[int]] = []
            if len(line_num_lists) == len(payout_vals) and all(
                len(nums) == k_horses for nums in line_num_lists
            ):
                slot_combos = line_num_lists
            else:
                flat_nums = [int(x) for x in re.findall(r"\d+", combo_cell) if 1 <= int(x) <= 18]
                if len(flat_nums) == len(payout_vals) * k_horses:
                    slot_combos = [
                        flat_nums[i * k_horses : (i + 1) * k_horses]
                        for i in range(len(payout_vals))
                    ]

            for nums, yen_val, pop_val in zip(slot_combos, payout_vals, pop_vals, strict=False):
                if bet_label != "枠連" and len(set(nums)) != k_horses:
                    continue
                combo_key = format_combination_key(bet_label, nums)
                deduped[(bet_label, combo_key)] = RacePayoutRecord(
                    race_id=race_id,
                    bet_type=bet_label,
                    combination=combo_key,
                    payout_yen=yen_val,
                    popularity=pop_val if (pop_val is not None and pop_val >= 1) else None,
                )
    return sorted(deduped.values(), key=lambda r: (r.bet_type, r.combination))


def _extract_horse_incident_notes(
    tables: list[list[list[str]]],
    realized_entries: list[HorseEntry],
) -> dict[int, str]:
    """結果テーブルの備考列および制裁・出来事表から個体別の不利・出遅れ・落鉄メモを抽出する。"""
    notes_by_num: dict[int, list[str]] = {}
    for entry in realized_entries:
        row_note = entry.qualitative_note.strip()
        if row_note:
            notes_by_num.setdefault(entry.horse_number, []).append(row_note)

    incident_keywords = ("制裁", "出来事", "備考", "落鉄", "進路", "不利", "出遅", "躓")
    for table in tables:
        for row in table:
            joined = " ".join(row).strip()
            if not joined or not any(k in joined for k in incident_keywords):
                continue
            clauses = [seg.strip() for seg in re.split(r"[。\n]+", joined) if seg.strip()]
            for clause in clauses:
                for entry in realized_entries:
                    if not entry.horse_name or entry.horse_name not in clause:
                        continue
                    # 加害馬記述（「馬名号は、斜行したため」で被害側でない場合）は不利救済から除外
                    offender_pat = (
                        rf"{re.escape(entry.horse_name)}号?(?:(?!号[のがはも]).)*?"
                        r"(?:斜行|外に張|内にささ|ふらつ)"
                    )
                    victim_pat = (
                        rf"(?:ため|より)[^。]*?{re.escape(entry.horse_name)}"
                        r"[^。]*?(?:進路|不利|躓|接触|ブレーキ)"
                    )
                    if re.search(offender_pat, clause) and not re.search(victim_pat, clause):
                        tag = "斜行癖注意"
                    elif any(t in clause for t in ("進路が狭", "進路狭", "詰ま", "ブレーキ")):
                        tag = "進路狭不利"
                    elif "不利" in clause or "接触" in clause:
                        tag = "道中接触不利"
                    elif "落鉄" in clause:
                        tag = "落鉄"
                    elif "出遅" in clause:
                        tag = "出遅れ"
                    elif "躓" in clause:
                        tag = "発馬躓き"
                    else:
                        continue
                    cur_list = notes_by_num.setdefault(entry.horse_number, [])
                    if tag not in cur_list:
                        cur_list.append(tag)

    return {num: "・".join(items)[:120] for num, items in notes_by_num.items() if items}


def parse_full_race_result_html(
    html_text: str,
    race_id: str,
    site_race_id: str | None = None,
) -> ParsedFullRaceResult:
    """確定結果 HTML から事前特徴量シェル・クラス補正テレメトリ・全券種払戻を抽出する。"""
    parser = _ShutubaTableHTMLParser()
    parser.feed(html_text)

    race_name = parser.race_name or "取得確定レース"
    meta_joined = " ".join([race_name, *parser.race_meta_texts]) or html_text
    venue_code = (
        site_race_id[4:6]
        if (site_race_id and len(site_race_id) == 12)
        else (race_id[8:10] if len(race_id) == 12 else "")
    )
    venue_hint = JRA_VENUE_MAP.get(venue_code, "")
    course, distance_m, is_obstacle = extract_normalized_course(
        meta_joined,
        default_course="芝2000m",
        venue_hint=venue_hint,
    )
    cond_match = _COND_PATTERN.search(meta_joined)
    raw_cond = cond_match.group(1) if cond_match else "良"
    track_condition = "稍重" if raw_cond == "稍" else raw_cond
    class_code = infer_race_class_code(meta_joined)
    class_offset = CLASS_SPEED_OFFSETS.get(class_code, 0.0)

    if is_obstacle:
        return ParsedFullRaceResult(
            race_id=race_id,
            race_name=race_name,
            course=course,
            track_condition=track_condition,
            is_obstacle=True,
            race_class_code=class_code,
            distance_m=distance_m,
            race_pace_diff=None,
            pre_race_entries=[],
            telemetry=[],
            payouts=[],
        )

    realized_entries = parse_race_result_html(
        html_text=html_text,
        race_id=race_id,
        default_race_name=race_name,
        default_course=course,
        default_condition=track_condition,
    )
    lap_last3f, race_pace_diff, outside_depths = _extract_lap_pace_and_outside_depths(parser.tables)
    incident_notes = _extract_horse_incident_notes(
        [*parser.tables, *parser.multiline_tables],
        realized_entries,
    )
    payouts = parse_race_payouts_from_multiline_tables(parser.multiline_tables, race_id=race_id)

    pre_race_shells: list[HorseEntry] = []
    telemetry_rows: list[RaceTelemetryRecord] = []

    for real_e in realized_entries:
        # リーク防止のため事前シェルには当該走の時計・上がり・備考を入れず初期値化
        pre_race_shells.append(
            real_e.model_copy(
                update={
                    "course": course,
                    "track_condition": track_condition,
                    "speed_index": 88.0,
                    "last_3f_avg": 35.5,
                    "running_style": RunningStyle.STALK,
                    "qualitative_note": "",
                    "closing_kick_index": 0.0,
                    "corner_gain_index": 0.0,
                    "prev_outside_loss": 0.0,
                }
            )
        )
        adj_speed = round(min(max(real_e.speed_index + class_offset, 50.0), 135.0), 2)
        closing_kick = (
            round(min(max(lap_last3f - real_e.last_3f_avg, -5.0), 5.0), 3)
            if lap_last3f is not None
            else real_e.closing_kick_index
        )
        out_loss = float(outside_depths.get(real_e.horse_number, 0))
        telemetry_rows.append(
            RaceTelemetryRecord(
                race_id=race_id,
                horse_number=real_e.horse_number,
                horse_name=real_e.horse_name,
                realized_speed_fig=adj_speed,
                realized_last3f=real_e.last_3f_avg,
                realized_closing_kick=closing_kick,
                realized_corner_gain=real_e.corner_gain_index,
                realized_outside_loss=out_loss,
                realized_style=real_e.running_style,
                race_pace_diff=race_pace_diff,
                race_class_code=class_code,
                distance_m=distance_m,
                realized_incident_note=incident_notes.get(real_e.horse_number, ""),
            )
        )

    return ParsedFullRaceResult(
        race_id=race_id,
        race_name=race_name,
        course=course,
        track_condition=track_condition,
        is_obstacle=False,
        race_class_code=class_code,
        distance_m=distance_m,
        race_pace_diff=race_pace_diff,
        pre_race_entries=pre_race_shells,
        telemetry=telemetry_rows,
        payouts=payouts,
    )


def parse_exotic_odds_spec(race_id: str, spec: str) -> list[MarketOddsRecord]:
    """'馬連1-4=9.8, ワイド1-4=3.9-4.5, 複勝4=2.1-2.8' 形式の実オッズ文字列を解析する。

    複勝・ワイド等の範囲オッズ (3.9-4.5) は過大評価を防ぐため保守的に下限値 (3.9) を採用する。
    """
    spec_pattern = re.compile(
        r"^(単勝|複勝|枠連|馬連|ワイド|馬単|三連複|3連複|三連単|3連単)[:：\s]*([0-9\-→/,\s]+)$"
    )
    records: list[MarketOddsRecord] = []
    for raw_item in spec.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"実オッズ指定は '券種馬番=オッズ' 形式で入力してください: {item}")
        lhs, rhs = item.split("=", 1)
        m_lhs = spec_pattern.match(lhs.strip())
        if not m_lhs:
            raise ValueError(f"券種または馬番組み合わせを認識できません: {lhs}")
        bet_type = m_lhs.group(1)
        if bet_type == "3連複":
            bet_type = "三連複"
        elif bet_type == "3連単":
            bet_type = "三連単"

        nums = [int(x) for x in re.findall(r"\d+", m_lhs.group(2)) if 1 <= int(x) <= 18]
        expected_k = _BET_TYPE_HORSES_COUNT[bet_type]
        if len(nums) != expected_k or (bet_type != "枠連" and len(set(nums)) != expected_k):
            raise ValueError(f"{bet_type} の馬番数が不正です: {lhs}")

        odds_matches = re.findall(r"\d+(?:\.\d+)?", rhs.replace(",", ""))
        if not odds_matches:
            raise ValueError(f"オッズ数値を抽出できません: {rhs}")
        lower_odds = float(odds_matches[0])
        if lower_odds <= 1.0:
            raise ValueError(f"実オッズは 1.0 より大きい必要があります: {item}")

        records.append(
            MarketOddsRecord(
                race_id=race_id,
                bet_type=bet_type,
                combination=format_combination_key(bet_type, nums),
                odds=round(lower_odds, 2),
            )
        )
    return records


def parse_exotic_odds_html(
    html_text: str,
    race_id: str,
    default_bet_type: str = "馬連",
) -> list[MarketOddsRecord]:
    """保存済みオッズ表 HTML から券種別の実オッズ一覧を抽出する（範囲オッズは下限値採用）。"""
    parser = _ShutubaTableHTMLParser()
    parser.feed(html_text)

    bt = default_bet_type.strip()
    if bt == "3連複":
        bt = "三連複"
    elif bt == "3連単":
        bt = "三連単"
    if bt not in _BET_TYPE_HORSES_COUNT:
        raise ValueError(f"未対応の券種です: {bt}")

    deduped: dict[tuple[str, str], MarketOddsRecord] = {}
    for table in parser.tables:
        for row in table:
            if len(row) < 2:
                continue
            row_bt = bt
            combo_col = row[0]
            odds_col = row[1]
            if row[0].replace(" ", "") in _BET_TYPE_HORSES_COUNT and len(row) >= 3:
                row_bt = row[0].replace(" ", "")
                combo_col = row[1]
                odds_col = row[2]
            row_k = _BET_TYPE_HORSES_COUNT[row_bt]
            nums = [int(x) for x in re.findall(r"\d+", combo_col) if 1 <= int(x) <= 18]
            if len(nums) != row_k or (row_bt != "枠連" and len(set(nums)) != row_k):
                continue
            odds_nums = re.findall(r"\d+(?:\.\d+)?", odds_col.replace(",", ""))
            if not odds_nums:
                continue
            val = float(odds_nums[0])
            if val <= 1.0 or val > 99999.0:
                continue
            combo_key = format_combination_key(row_bt, nums)
            deduped[(row_bt, combo_key)] = MarketOddsRecord(
                race_id=race_id,
                bet_type=row_bt,
                combination=combo_key,
                odds=round(val, 2),
            )
    return sorted(deduped.values(), key=lambda r: (r.bet_type, r.combination))


class RateLimitedHtmlFetcher:
    """対象サーバーへの負荷を抑える最小リクエスト間隔保証付きの HTML フェッチャー。"""

    def __init__(
        self,
        min_interval_sec: float = 2.0,
        timeout_sec: float = 15.0,
        user_agent: str = "KeibaAIResearchBot/0.2 (+https://github.com/TakahiroOnodera/keiba-ai_with_gemini)",
    ) -> None:
        if min_interval_sec < 1.0:
            raise ValueError(
                "サーバー負荷軽減のため min_interval_sec は 1.0 秒以上に設定してください。"
            )
        self._min_interval_sec = min_interval_sec
        self._timeout_sec = timeout_sec
        self._user_agent = user_agent
        self._last_request_ts: float = 0.0

    def fetch_html_text(self, url: str) -> str:
        """レート制限とサーキットブレーカー（403/429即時停止）を遵守して HTML を取得する。"""
        if not url.startswith(("https://", "http://")):
            raise ValueError("URL は http:// または https:// スキームのみ許可されています。")

        elapsed = time.monotonic() - self._last_request_ts
        if self._last_request_ts > 0.0 and elapsed < self._min_interval_sec:
            time.sleep(self._min_interval_sec - elapsed)

        req = urllib.request.Request(url, headers={"User-Agent": self._user_agent})  # noqa: S310
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:  # noqa: S310
                status_code = getattr(resp, "status", 200)
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            self._last_request_ts = time.monotonic()
            if exc.code in (403, 429, 451, 503):
                msg = f"HTTP {exc.code} を検知したため取得を安全停止しました ({url})"
                raise CrawlCircuitBreakerError(msg) from exc
            raise
        self._last_request_ts = time.monotonic()

        if status_code in (403, 429, 451):
            raise CrawlCircuitBreakerError(
                f"HTTP {status_code} を検知したため取得を安全停止しました ({url})"
            )

        html_text = decode_race_html(raw_bytes)
        lowered = html_text.lower()
        if any(
            tok in lowered
            for tok in ("cf-turnstile", "g-recaptcha", "hcaptcha", "verify you are human")
        ):
            raise CrawlCircuitBreakerError(
                f"ボット検証・アクセス制限画面を検知したため即時安全停止しました ({url})"
            )
        return html_text

    def fetch_and_parse(self, url: str, race_id: str) -> list[HorseEntry]:
        """レート制限を遵守して URL から出馬表 HTML を取得・パースする。"""
        html_text = self.fetch_html_text(url)
        return parse_shutuba_html(html_text=html_text, race_id=race_id)

    def fetch_and_parse_result(self, url: str, race_id: str) -> list[HorseEntry]:
        """レート制限を遵守して URL から確定レース結果 HTML を取得・パースする。"""
        html_text = self.fetch_html_text(url)
        return parse_race_result_html(html_text=html_text, race_id=race_id)


class LiveHtmlFetcherProtocol(Protocol):
    """当日レース・実オッズ取得用の HTML/JSON テキストフェッチャープロトコル。"""

    def fetch_html_text(self, url: str) -> str: ...


_JRA_API_ODDS_TYPES: dict[str, str] = {
    "1": "単勝",
    "2": "複勝",
    "3": "枠連",
    "4": "馬連",
    "5": "ワイド",
    "6": "馬単",
    "7": "三連複",
    "8": "三連単",
}


def extract_site_race_id(race_or_url: str) -> str:
    """12桁のサイト固有 race_id または出馬表 URL から JRA の site_race_id を抽出・検証する。"""
    raw = race_or_url.strip()
    m_param = re.search(r"race_id=(\d{12})", raw)
    if m_param:
        sid = m_param.group(1)
    else:
        m_digits = re.search(r"(?<!\d)(\d{12})(?!\d)", raw)
        if not m_digits:
            raise ValueError(
                f"12桁の site_race_id または race_id=... を含む URL を指定してください: {raw}"
            )
        sid = m_digits.group(1)

    venue_code = sid[4:6]
    race_no = sid[10:12]
    if venue_code not in JRA_VENUE_MAP or not (1 <= int(race_no) <= 12):
        raise ValueError(f"JRA 平地・開催場コード (01..10) 以外の race_id は対象外です: {sid}")
    return sid


def extract_kaisai_date_from_shutuba_html(html_text: str) -> str | None:
    """出馬表 HTML の <title> またはヘッダー領域から開催日 (YYYYMMDD) を抽出する。"""
    title_match = re.search(r"<title>(.*?)</title>", html_text, flags=re.DOTALL | re.IGNORECASE)
    search_targets = [title_match.group(1)] if title_match else []
    search_targets.append(html_text[:20000])
    for chunk in search_targets:
        dt_m = re.search(r"(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})日", chunk)
        if dt_m:
            yr, mo, dy = int(dt_m.group(1)), int(dt_m.group(2)), int(dt_m.group(3))
            if 1 <= mo <= 12 and 1 <= dy <= 31:
                return f"{yr:04d}{mo:02d}{dy:02d}"
    return None


def _normalize_post_time_token(raw_hhmm: str) -> str:
    parts = raw_hhmm.strip().split(":")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return ""
    hh, mm = int(parts[0]), int(parts[1])
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return ""
    return f"{hh:02d}:{mm:02d}"


def parse_live_day_race_items(html_text: str, kaisai_date: str) -> list[LiveDayRaceItem]:
    """開催日レース一覧 HTML から発走時刻・結果確定状態・WIN5対象フラグ付きで候補を抽出する。"""
    kdt = kaisai_date.strip().replace("-", "")
    pairs = parse_race_ids_from_list_html(html_text, kaisai_date=kdt)
    title_by_sid: dict[str, str] = {}
    time_by_sid: dict[str, str] = {}
    result_sids: set[str] = set()
    win5_sids: set[str] = set()

    # <li> ブロックがある場合はブロック単位で時刻・WIN5バッジを安全に紐付ける
    for li_m in re.finditer(r"<li\b[^>]*>(.*?)</li>", html_text, flags=re.DOTALL | re.IGNORECASE):
        block = li_m.group(1)
        sid_m = re.search(r"race_id=(\d{12})", block)
        if not sid_m:
            continue
        b_sid = sid_m.group(1)
        t_m = re.search(r"\b([012]?\d:[0-5]\d)\b", block)
        if t_m and b_sid not in time_by_sid:
            norm_t = _normalize_post_time_token(t_m.group(1))
            if norm_t:
                time_by_sid[b_sid] = norm_t
        if re.search(r"win\s*5|icon_win5", block, flags=re.IGNORECASE):
            win5_sids.add(b_sid)

    for m in re.finditer(
        r'href=["\']?([^"\'>\s]*race_id=(\d{12})[^"\'>\s]*)["\']?[^>]*>(.*?)</a>',
        html_text,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        href_val = m.group(1)
        sid = m.group(2)
        raw_anchor_inner = m.group(3)
        if "result.html" in href_val.lower():
            result_sids.add(sid)
        if re.search(r"win\s*5|icon_win5", raw_anchor_inner, flags=re.IGNORECASE):
            win5_sids.add(sid)
        inner = re.sub(r"<[^>]+>", " ", raw_anchor_inner)
        inner = re.sub(r"\s+", " ", inner).strip()
        t_m = re.search(r"\b([012]?\d:[0-5]\d)\b", inner)
        if t_m and sid not in time_by_sid:
            norm_t = _normalize_post_time_token(t_m.group(1))
            if norm_t:
                time_by_sid[sid] = norm_t
        m_title = re.search(r"(?:\d{1,2}R\s+)?([^\d\s][^\n]{1,24})", inner)
        if m_title and sid not in title_by_sid:
            cand = re.sub(r"\s*\d{1,2}:\d{2}.*$", "", m_title.group(1)).strip()
            cand = re.sub(r"\s*[芝ダ障]\d{3,4}m.*$", "", cand).strip()
            cand = re.sub(r"\bWIN5\b", "", cand, flags=re.IGNORECASE).strip()
            if cand and cand not in ("出馬表", "結果", "オッズ"):
                title_by_sid[sid] = cand

    items: list[LiveDayRaceItem] = []
    for sid, norm_id in pairs:
        venue_name = JRA_VENUE_MAP.get(sid[4:6], "JRA")
        r_no = int(sid[10:12])
        r_name = title_by_sid.get(sid, "")
        p_time = time_by_sid.get(sid, "")
        suffix = f" {r_name}" if r_name else ""
        time_part = f" [{p_time}]" if p_time else ""
        items.append(
            LiveDayRaceItem(
                site_race_id=sid,
                norm_race_id=norm_id,
                venue_name=venue_name,
                race_number=r_no,
                race_name=r_name,
                post_time=p_time,
                is_result_available=(sid in result_sids),
                is_win5_leg=(sid in win5_sids),
                label=f"{venue_name}{r_no}R{suffix}{time_part} ({sid})",
            )
        )
    return items


def _parse_positive_odds_token(raw_tok: object) -> float | None:
    if raw_tok is None:
        return None
    cleaned = str(raw_tok).strip().replace(",", "")
    if not re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        return None
    val = float(cleaned)
    if val < 1.0 or val >= 9999.0:
        return None
    return round(val, 2)


def parse_netkeiba_jra_odds_json(
    json_text: str,
    norm_race_id: str,
) -> tuple[dict[int, float], list[MarketOddsRecord], str | None]:
    """JRA 実オッズ JSON API レスポンスから単勝辞書・市場実オッズ一覧・公式発表時刻を抽出する。"""
    payload = json.loads(json_text)
    if not isinstance(payload, dict):
        return {}, [], None
    data = payload.get("data")
    if not isinstance(data, dict):
        return {}, [], None

    raw_dt = data.get("official_datetime")
    official_dt = str(raw_dt).strip() if raw_dt else None
    odds_root = data.get("odds")
    if not isinstance(odds_root, dict):
        return {}, [], official_dt

    win_by_num: dict[int, float] = {}
    deduped: dict[tuple[str, str], MarketOddsRecord] = {}

    for type_code, pool_map in odds_root.items():
        bet_type = _JRA_API_ODDS_TYPES.get(str(type_code))
        if bet_type is None or not isinstance(pool_map, dict):
            continue
        expected_len = _BET_TYPE_HORSES_COUNT[bet_type]
        for raw_key, arr in pool_map.items():
            key_str = str(raw_key).strip()
            if len(key_str) != expected_len * 2 or not key_str.isdigit():
                continue
            if not isinstance(arr, list) or not arr:
                continue
            # 複勝・ワイドの範囲オッズ [min, max, pop] でも常に先頭の下限値 arr[0] を採用
            odds_val = _parse_positive_odds_token(arr[0])
            if odds_val is None:
                continue
            nums = [int(key_str[i : i + 2]) for i in range(0, len(key_str), 2)]
            max_no = 8 if bet_type == "枠連" else 18
            if any(n < 1 or n > max_no for n in nums):
                continue
            if bet_type != "枠連" and len(set(nums)) != len(nums):
                continue

            combo_key = format_combination_key(bet_type, nums)
            if bet_type == "単勝":
                win_by_num[nums[0]] = odds_val
            deduped[(bet_type, combo_key)] = MarketOddsRecord(
                race_id=norm_race_id,
                bet_type=bet_type,
                combination=combo_key,
                odds=odds_val,
            )

    records = sorted(deduped.values(), key=lambda r: (r.bet_type, r.combination))
    return win_by_num, records, official_dt


@dataclass(frozen=True)
class LiveRaceBundle:
    """当日出馬表 HTML と複数券種実オッズ API から一括取得・統合されたレースデータ束。"""

    site_race_id: str
    norm_race_id: str
    entries: list[HorseEntry]
    market_odds: list[MarketOddsRecord]
    official_odds_datetime: str | None
    is_predraw_unnumbered: bool = False


def fetch_live_jra_race_bundle(
    fetcher: LiveHtmlFetcherProtocol,
    race_or_url: str,
    norm_race_id_override: str | None = None,
    include_exotic_odds: bool = True,
    allow_unnumbered_predraw: bool = False,
    shutuba_url_template: str = "https://race.netkeiba.com/race/shutuba.html?race_id={site_race_id}",
    odds_api_url_template: str = (
        "https://race.netkeiba.com/api/api_get_jra_odds.html"
        "?race_id={site_race_id}&type={odds_type}&action=init&compress=0"
    ),
) -> LiveRaceBundle:
    """site_race_id または出馬表 URL から出馬表と主要券種の最新実オッズを一括取得する。"""
    site_race_id = extract_site_race_id(race_or_url)
    shutuba_url = (
        race_or_url.strip()
        if race_or_url.strip().startswith(("https://", "http://"))
        and "shutuba" in race_or_url.lower()
        else shutuba_url_template.format(site_race_id=site_race_id)
    )
    shutuba_html = fetcher.fetch_html_text(shutuba_url)

    if norm_race_id_override and norm_race_id_override.strip():
        norm_race_id = norm_race_id_override.strip()
    else:
        kaisai_dt = extract_kaisai_date_from_shutuba_html(shutuba_html)
        if not kaisai_dt:
            raise ValueError(
                "出馬表 HTML から開催日を自動特定できません。--race-id を明示指定してください。"
            )
        resolved = normalize_jra_site_race_id(site_race_id, kaisai_dt)
        if resolved is None:
            raise ValueError(f"正規化 race_id への変換に失敗しました: {site_race_id}")
        norm_race_id = resolved

    probe_parser = _ShutubaTableHTMLParser()
    probe_parser.feed(shutuba_html)
    meta_joined = " ".join(probe_parser.race_meta_texts)
    _, _, is_obstacle = extract_normalized_course(meta_joined)
    if is_obstacle:
        raise ValueError(
            f"対象レース ({site_race_id}) は障害競走のため平地専用41特徴量モデルの対象外です。"
        )

    is_predraw_unnumbered = False
    try:
        raw_entries = parse_shutuba_html(
            html_text=shutuba_html,
            race_id=norm_race_id,
            allow_unnumbered_predraw=False,
        )
    except ValueError:
        if not allow_unnumbered_predraw:
            raise
        raw_entries = parse_shutuba_html(
            html_text=shutuba_html,
            race_id=norm_race_id,
            allow_unnumbered_predraw=True,
        )
        is_predraw_unnumbered = True

    odds_types = (
        ()
        if is_predraw_unnumbered
        else (("1", "4", "5", "6", "7") if include_exotic_odds else ("1",))
    )
    merged_win_odds: dict[int, float] = {}
    merged_market_map: dict[tuple[str, str], MarketOddsRecord] = {}
    official_dt: str | None = None

    for otype in odds_types:
        api_url = odds_api_url_template.format(site_race_id=site_race_id, odds_type=otype)
        raw_json = fetcher.fetch_html_text(api_url)
        w_map, m_recs, dt_val = parse_netkeiba_jra_odds_json(
            json_text=raw_json,
            norm_race_id=norm_race_id,
        )
        merged_win_odds.update(w_map)
        for rec in m_recs:
            merged_market_map[(rec.bet_type, rec.combination)] = rec
        if dt_val and official_dt is None:
            official_dt = dt_val

    updated_entries = [
        entry.model_copy(update={"odds": merged_win_odds[entry.horse_number]})
        if entry.horse_number in merged_win_odds
        else entry
        for entry in raw_entries
    ]
    sorted_odds = sorted(
        merged_market_map.values(),
        key=lambda r: (r.bet_type, r.combination),
    )
    return LiveRaceBundle(
        site_race_id=site_race_id,
        norm_race_id=norm_race_id,
        entries=updated_entries,
        market_odds=sorted_odds,
        official_odds_datetime=official_dt,
        is_predraw_unnumbered=is_predraw_unnumbered,
    )


_HORSE_ID_HREF_RE = re.compile(r"/horse/(?:result/recent/)?([0-9a-zA-Z]{6,12})/?")


class _ShutubaPastPedigreeParser(HTMLParser):
    """netkeiba shutuba_past.html から全出走馬の (父, 馬名, 母, 母父) 血統情報を抽出する。"""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[HorsePedigreeRecord] = []
        self._in_row = False
        self._active_slot: str | None = None
        self._slot_depth = 0
        self._in_horse_anchor = False

        self._sire_parts: list[str] = []
        self._horse_parts: list[str] = []
        self._anchor_parts: list[str] = []
        self._dam_parts: list[str] = []
        self._bms_parts: list[str] = []
        self._horse_id: str = ""

    def _reset_row(self) -> None:
        self._active_slot = None
        self._slot_depth = 0
        self._in_horse_anchor = False
        self._sire_parts = []
        self._horse_parts = []
        self._anchor_parts = []
        self._dam_parts = []
        self._bms_parts = []
        self._horse_id = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls_tokens = set(attr_map.get("class", "").split())

        if tag == "tr":
            self._in_row = True
            self._reset_row()
            return

        if not self._in_row:
            return

        if tag == "div":
            if self._active_slot is not None:
                self._slot_depth += 1
            elif "Horse01" in cls_tokens:
                self._active_slot = "Horse01"
                self._slot_depth = 1
            elif "Horse02" in cls_tokens:
                self._active_slot = "Horse02"
                self._slot_depth = 1
            elif "Horse03" in cls_tokens:
                self._active_slot = "Horse03"
                self._slot_depth = 1
            elif "Horse04" in cls_tokens:
                self._active_slot = "Horse04"
                self._slot_depth = 1
        elif tag == "a" and self._active_slot == "Horse02":
            href = attr_map.get("href", "")
            m_hid = _HORSE_ID_HREF_RE.search(href)
            if m_hid:
                self._horse_id = m_hid.group(1)
                self._in_horse_anchor = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_horse_anchor:
            self._in_horse_anchor = False
        elif tag == "div" and self._active_slot is not None:
            self._slot_depth -= 1
            if self._slot_depth <= 0:
                self._active_slot = None
                self._slot_depth = 0
        elif tag == "tr" and self._in_row:
            self._finalize_row()
            self._in_row = False
            self._reset_row()

    def handle_data(self, data: str) -> None:
        if not self._in_row or self._active_slot is None:
            return
        if self._active_slot == "Horse01":
            self._sire_parts.append(data)
        elif self._active_slot == "Horse02":
            self._horse_parts.append(data)
            if self._in_horse_anchor:
                self._anchor_parts.append(data)
        elif self._active_slot == "Horse03":
            self._dam_parts.append(data)
        elif self._active_slot == "Horse04":
            self._bms_parts.append(data)

    def _finalize_row(self) -> None:
        sire = re.sub(r"\s+", " ", html_lib.unescape("".join(self._sire_parts))).strip()
        raw_horse = (
            "".join(self._anchor_parts) if self._anchor_parts else "".join(self._horse_parts)
        )
        horse = re.sub(r"\s+", " ", html_lib.unescape(raw_horse)).strip()
        dam = re.sub(r"\s+", " ", html_lib.unescape("".join(self._dam_parts))).strip()
        bms_raw = re.sub(r"\s+", " ", html_lib.unescape("".join(self._bms_parts))).strip()
        bms = re.sub(r"^[(（]+|[)）]+$", "", bms_raw).strip()

        if not sire or not horse:
            return
        if sire in ("父", "種牡馬") or horse in ("馬名", "馬名(父/母)"):
            return
        if bms in ("母父", "(母父)", "BMS"):
            bms = ""
        self.records.append(
            HorsePedigreeRecord(
                horse_name=horse,
                sire_name=sire,
                dam_name=dam,
                bms_name=bms,
                horse_id=self._horse_id,
            )
        )


def parse_shutuba_past_pedigrees(html_text: str) -> list[HorsePedigreeRecord]:
    """shutuba_past.html（馬柱ページ）1ページから全出走馬の血統（父・母・母父）を抽出する。"""
    parser = _ShutubaPastPedigreeParser()
    parser.feed(html_text)
    deduped: dict[str, HorsePedigreeRecord] = {}
    for rec in parser.records:
        deduped[rec.horse_name] = rec
    return list(deduped.values())
