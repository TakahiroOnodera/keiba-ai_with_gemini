"""公開出馬表 HTML パーサーおよびレート制限（礼儀正しいクロール間隔）付きフェッチャー。

UTF-8 / EUC-JP / Shift_JIS の自動文字コード判定に対応し、保存済みローカル HTML ファイルまたは
指定 URL から出走馬テーブルを抽出して正規化済み HorseEntry リストへ変換する。
"""

from __future__ import annotations

import re
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from keiba_ai.data.repository import normalize_column_name, normalize_running_style
from keiba_ai.schemas import HorseEntry

_COURSE_PATTERN = re.compile(
    r"((?:東京|中山|京都|阪神|中京|新潟|福島|小倉|札幌|函館)?[芝ダ障]\d{3,4}m)"
)
_COND_PATTERN = re.compile(r"馬場[:：]?\s*(良|稍重|稍|重|不良)")
_BODY_WEIGHT_PATTERN = re.compile(r"(\d{3})\s*(?:\(([+-]?\d+)\))?")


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
                running_style=style_val,  # type: ignore[arg-type]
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

        req = urllib.request.Request(url, headers={"User-Agent": self._user_agent})
        with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:  # noqa: S310
            raw_bytes = resp.read()
        self._last_request_ts = time.monotonic()

        html_text = decode_race_html(raw_bytes)
        return parse_shutuba_html(html_text=html_text, race_id=race_id)
