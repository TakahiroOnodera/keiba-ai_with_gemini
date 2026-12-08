"""環境変数およびアプリケーション設定ローダー。

APIキー等の機密情報は SecretStr で保持し、ログや文字列表現への露出を防止する。
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr

_DEPRECATED_PREFIXES = ("gemini-1.5-", "gemini-2.0-", "gemini-2.5-", "gemini-4-argon")
_DEFAULT_GEMINI_MODEL = "gemini-4-carbon"
_DEFAULT_DECISION_MODEL = "gemini-decision-1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def normalize_gemini_model(model_name: str) -> str:
    """非推奨レガシーモデル指定時に現行推奨モデル (gemini-4-hydrogen) へ自動置換する。"""
    cleaned = model_name.strip()
    if not cleaned or cleaned.startswith(_DEPRECATED_PREFIXES):
        return _DEFAULT_GEMINI_MODEL
    return cleaned


class Settings(BaseModel):
    """システム全体の設定パラメータ。"""

    gemini_api_key: SecretStr | None = Field(
        default=None,
        description="Gemini API キー（SecretStr によりログ出力時の漏洩をブロック）",
    )
    gemini_model: str = Field(
        default=_DEFAULT_GEMINI_MODEL,
        description="定性推論・買い目合成に使用するプライマリ Interactions API モデル",
    )
    fallback_gemini_models: tuple[str, ...] = Field(
        default=("gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-3.5-flash"),
        description="無料枠制限 (429) や高負荷 (503) 発生時に自動切替する代替モデル順序",
    )
    decision_model: str = Field(
        default=_DEFAULT_DECISION_MODEL,
        description="参戦可否・展開判定ゲートに使用する Decisions API モデル",
    )
    duckdb_path: Path = Field(
        default=Path("data/keiba.duckdb"),
        description="ローカル DuckDB ファイルの保存パス",
    )
    min_expected_value: float = Field(
        default=1.05,
        ge=0.0,
        description="投資検討対象とする最小期待値（EV）閾値",
    )
    min_decision_prob: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Decisions API の参戦確率 (noul) 最小閾値",
    )

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> Settings:
        """環境変数およびプロジェクトルートの .env ファイルから設定を読み込む。"""
        target_env = env_file
        if target_env is None and (PROJECT_ROOT / ".env").exists():
            target_env = PROJECT_ROOT / ".env"
        load_dotenv(dotenv_path=target_env, override=False)

        raw_key = os.getenv("GEMINI_API_KEY", "").strip()
        secret_key = (
            SecretStr(raw_key) if raw_key and raw_key != "your_gemini_api_key_here" else None
        )

        raw_model = os.getenv("KEIBA_GEMINI_MODEL", _DEFAULT_GEMINI_MODEL)
        decision_model = os.getenv("KEIBA_DECISION_MODEL", _DEFAULT_DECISION_MODEL).strip()
        default_db = str(PROJECT_ROOT / "data" / "keiba.duckdb")
        raw_db = os.getenv("KEIBA_DUCKDB_PATH", default_db).strip()
        duckdb_path = Path(raw_db)
        if raw_db != ":memory:" and not duckdb_path.is_absolute():
            duckdb_path = PROJECT_ROOT / duckdb_path
        min_ev = float(os.getenv("KEIBA_MIN_EXPECTED_VALUE", "1.05"))
        min_prob = float(os.getenv("KEIBA_MIN_DECISION_PROB", "0.55"))

        return cls(
            gemini_api_key=secret_key,
            gemini_model=normalize_gemini_model(raw_model),
            decision_model=decision_model or _DEFAULT_DECISION_MODEL,
            duckdb_path=duckdb_path,
            min_expected_value=min_ev,
            min_decision_prob=min_prob,
        )
