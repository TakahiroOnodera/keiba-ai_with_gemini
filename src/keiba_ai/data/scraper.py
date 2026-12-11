"""公開出馬表 HTML パーサーおよびレート制限（礼儀正しいクロール間隔）付きフェッチャー。

UTF-8 / EUC-JP / Shift_JIS の自動文字コード判定に対応し、保存済みローカル HTML ファイルまたは
指定 URL から出走馬テーブルを抽出して正規化済み HorseEntry リストへ変換する。
"""

from __future__ import annotations

import re
import time
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from keiba_ai.data.repository import normalize_column_name, normalize_running_style
from keiba_ai.schemas import HorseEntry, RunningStyle

_COURSE_PATTERN = re.compile(
    r"((?:東京|中山|京都|阪神|中京|新潟|福島|小倉|札幌|函館)?[芝ダ障]\d{3,4}m)"
)
_COND_PATTERN = re.compile(r"馬場[:：]?\s*(良|稍重|稍|重|不良)")
_BODY_WEIGHT_PATTERN = re.compile(r"(\d{3})\s*(?:\(([+-]?\d+)\))?")
_RACE_TIME_PATTERN = re.compile(r"^(?:(\d+):)?(\d{1,2}(?:\.\d+)?)$")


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

        self._in_race_name = False
        self._in_race_meta = False
        self._in_table = False
        self._in_row = False
        self._in_cell = False

        self._current_table: list[list[str]] = []
        self._current_row: list[str] = []
        self._current_cell_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls_tokens = set(attr_map.get("class", "").split())

        if tag in ("h1", "div", "span") and ("RaceName" in cls_tokens or "racename" in cls_tokens):
            self._in_race_name = True
        elif tag in ("div", "p", "span") and (
            "RaceData01" in cls_tokens or "racedata" in cls_tokens
        ):
            self._in_race_meta = True
        elif tag == "table":
            self._in_table = True
            self._current_table = []
        elif tag == "tr" and self._in_table:
            self._in_row = True
            self._current_row = []
        elif tag in ("th", "td") and self._in_row:
            self._in_cell = True
            self._current_cell_parts = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("h1", "div", "span") and self._in_race_name:
            self._in_race_name = False
        elif tag in ("div", "p", "span") and self._in_race_meta:
            self._in_race_meta = False
        elif tag in ("th", "td") and self._in_cell:
            cell_text = re.sub(r"\s+", " ", "".join(self._current_cell_parts)).strip()
            self._current_row.append(cell_text)
            self._in_cell = False
        elif tag == "tr" and self._in_row:
            if any(self._current_row):
                self._current_table.append(self._current_row)
            self._in_row = False
        elif tag == "table" and self._in_table:
            if self._current_table:
                self.tables.append(self._current_table)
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


def _extract_float(text: str, default: float) -> float:
    match = re.search(r"\d+(?:\.\d+)?", text.replace(",", ""))
    return float(match.group(0)) if match else default


def parse_shutuba_html(
    html_text: str,
    race_id: str,
    default_race_name: str = "取得レース",
    default_course: str = "芝2000m",
    default_condition: str = "良",
) -> list[HorseEntry]:
    """出馬表 HTML テキストから HorseEntry リストを抽出・正規化する。"""
    parser = _ShutubaTableHTMLParser()
    parser.feed(html_text)

    race_name = parser.race_name or default_race_name
    meta_joined = " ".join(parser.race_meta_texts) or html_text

    course_match = _COURSE_PATTERN.search(meta_joined)
    course = course_match.group(1) if course_match else default_course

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
    for row in target_rows:
        if len(row) < len(target_headers):
            padded = [*row, *([""] * (len(target_headers) - len(row)))]
        else:
            padded = row[: len(target_headers)]

        row_map = dict(zip(target_headers, padded, strict=True))
        raw_num = row_map.get("horse_number", "").strip()
        if not raw_num.isdigit():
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

        entries.append(
            HorseEntry(
                race_id=race_id,
                race_name=race_name,
                course=course,
                track_condition=track_condition,
                bracket_number=bracket_val,
                horse_number=int(raw_num),
                horse_name=row_map.get("horse_name", "").strip(),
                jockey_name=row_map.get("jockey_name", "").strip() or "未定",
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
    course_match = _COURSE_PATTERN.search(meta_joined)
    course = course_match.group(1) if course_match else default_course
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

        entries.append(
            HorseEntry(
                race_id=race_id,
                race_name=race_name,
                course=course,
                track_condition=track_condition,
                bracket_number=bracket_val,
                horse_number=num_val,
                horse_name=str(rmap.get("horse_name", "")).strip(),
                jockey_name=str(rmap.get("jockey_name", "")).strip() or "不明",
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

    def fetch_and_parse(self, url: str, race_id: str) -> list[HorseEntry]:
        """レート制限を遵守して URL から出馬表 HTML を取得・パースする。"""
        if not url.startswith(("https://", "http://")):
            raise ValueError("URL は http:// または https:// スキームのみ許可されています。")

        elapsed = time.monotonic() - self._last_request_ts
        if self._last_request_ts > 0.0 and elapsed < self._min_interval_sec:
            time.sleep(self._min_interval_sec - elapsed)

        req = urllib.request.Request(url, headers={"User-Agent": self._user_agent})  # noqa: S310
        with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:  # noqa: S310
            raw_bytes = resp.read()
        self._last_request_ts = time.monotonic()

        html_text = decode_race_html(raw_bytes)
        return parse_shutuba_html(html_text=html_text, race_id=race_id)

    def fetch_and_parse_result(self, url: str, race_id: str) -> list[HorseEntry]:
        """レート制限を遵守して URL から確定レース結果 HTML を取得・パースする。"""
        if not url.startswith(("https://", "http://")):
            raise ValueError("URL は http:// または https:// スキームのみ許可されています。")

        elapsed = time.monotonic() - self._last_request_ts
        if self._last_request_ts > 0.0 and elapsed < self._min_interval_sec:
            time.sleep(self._min_interval_sec - elapsed)

        req = urllib.request.Request(url, headers={"User-Agent": self._user_agent})  # noqa: S310
        with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:  # noqa: S310
            raw_bytes = resp.read()
        self._last_request_ts = time.monotonic()

        html_text = decode_race_html(raw_bytes)
        return parse_race_result_html(html_text=html_text, race_id=race_id)
