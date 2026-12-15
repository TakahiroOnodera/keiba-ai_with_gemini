"""環境変数およびアプリケーション設定ローダー。

APIキー等の機密情報は SecretStr で保持し、ログや文字列表現への露出を防止する。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr

if TYPE_CHECKING:
    from keiba_ai.schemas import AlphaHackConfig

_DEPRECATED_PREFIXES = ("gemini-1.5-", "gemini-2.0-", "gemini-2.5-", "gemini-4-argon")
_DEFAULT_GEMINI_MODEL = "gemini-4-carbon"
_DEFAULT_DECISION_MODEL = "gemini-decision-1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_default_model_path() -> Path:
    """環境変数 KEIBA_MODEL_PATH または標準の LightGBM モデル保存パスを解決する。"""
    default_model = str(PROJECT_ROOT / "models" / "lgbm_win.txt")
    raw_model_path = os.getenv("KEIBA_MODEL_PATH", default_model).strip() or default_model
    resolved = Path(raw_model_path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved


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
    model_path: Path = Field(
        default_factory=resolve_default_model_path,
        description="学習済み LightGBM モデルファイルの保存パス",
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
    enable_feedback_ev_adjustment: bool = Field(
        default=True,
        description="過去回顧シグナルに基づく次走定量勝率・EVの上限付き微小補正を有効化するか",
    )
    max_feedback_logit_delta: float = Field(
        default=0.10,
        ge=0.0,
        le=0.30,
        description="回顧シグナルによる1頭あたり最大ロジット補正幅（過学習防止ガードレール）",
    )
    auto_gemini_review_on_ledger: bool = Field(
        default=True,
        description="結果取込時に実戦台帳登録レースかつAPIキー設定済みならGemini深掘り回顧を自動実行するか",
    )
    enable_intraday_track_bias: bool = Field(
        default=True,
        description="当日リアルタイム馬場バイアス（同日・同場・同馬場の直前R傾向）動的補正を有効化するか",
    )
    enable_crowd_ai_shield: bool = Field(
        default=True,
        description="大衆AIプロキシによるAI過剰人気トラップ減点＆非混雑アルファ加点を有効化するか",
    )
    enable_trouble_notes_alpha: bool = Field(
        default=True,
        description="前走物理的不利・制裁備考および馬具・初条件触媒の非構造文脈補正を有効化するか",
    )
    enable_odds_momentum_guard: bool = Field(
        default=True,
        description="時系列オッズ変動（スマートマネー検知）および直前AIクラッシュ防衛補正を有効化するか",
    )
    enable_pace_correlated_exotics: bool = Field(
        default=True,
        description="先行圧・当日脚質バイアス適応型の展開相関モンテカルロ連勝式評価を有効化するか",
    )
    enable_market_selectivity_gate: bool = Field(
        default=True,
        description="超効率市場レースの見送り厳格化＆条件激変カオス優位選別ゲートを有効化するか",
    )
    max_alpha_total_logit_delta: float = Field(
        default=0.22,
        ge=0.0,
        le=0.45,
        description="市場ハック施策群の合算による1頭あたり最大ロジット補正幅（過学習防止上限）",
    )

    @staticmethod
    def _parse_env_bool(var_name: str, default: bool = True) -> bool:
        default_str = "true" if default else "false"
        raw = os.getenv(var_name, default_str).strip().lower()
        return raw not in ("0", "false", "no", "off")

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
        enable_fb_ev = cls._parse_env_bool("KEIBA_ENABLE_FEEDBACK_EV", True)
        max_fb_delta = float(os.getenv("KEIBA_MAX_FEEDBACK_LOGIT_DELTA", "0.10"))
        auto_gem_rev = cls._parse_env_bool("KEIBA_AUTO_GEMINI_REVIEW", True)

        enable_intraday = cls._parse_env_bool("KEIBA_ALPHA_INTRADAY_BIAS", True)
        enable_crowd = cls._parse_env_bool("KEIBA_ALPHA_CROWD_SHIELD", True)
        enable_trouble = cls._parse_env_bool("KEIBA_ALPHA_TROUBLE_NOTES", True)
        enable_momentum = cls._parse_env_bool("KEIBA_ALPHA_ODDS_MOMENTUM", True)
        enable_pace_mc = cls._parse_env_bool("KEIBA_ALPHA_PACE_EXOTICS", True)
        enable_selectivity = cls._parse_env_bool("KEIBA_ALPHA_SELECTIVITY_GATE", True)
        max_alpha_delta = float(os.getenv("KEIBA_MAX_ALPHA_LOGIT_DELTA", "0.22"))

        return cls(
            gemini_api_key=secret_key,
            gemini_model=normalize_gemini_model(raw_model),
            decision_model=decision_model or _DEFAULT_DECISION_MODEL,
            duckdb_path=duckdb_path,
            model_path=resolve_default_model_path(),
            min_expected_value=min_ev,
            min_decision_prob=min_prob,
            enable_feedback_ev_adjustment=enable_fb_ev,
            max_feedback_logit_delta=max_fb_delta,
            auto_gemini_review_on_ledger=auto_gem_rev,
            enable_intraday_track_bias=enable_intraday,
            enable_crowd_ai_shield=enable_crowd,
            enable_trouble_notes_alpha=enable_trouble,
            enable_odds_momentum_guard=enable_momentum,
            enable_pace_correlated_exotics=enable_pace_mc,
            enable_market_selectivity_gate=enable_selectivity,
            max_alpha_total_logit_delta=max_alpha_delta,
        )

    def to_alpha_config(self) -> AlphaHackConfig:
        """現在の Settings から市場ハック施策群の実行設定オブジェクトを生成する。"""
        from keiba_ai.schemas import AlphaHackConfig

        return AlphaHackConfig(
            enable_intraday_track_bias=self.enable_intraday_track_bias,
            enable_crowd_ai_shield=self.enable_crowd_ai_shield,
            enable_trouble_notes_alpha=self.enable_trouble_notes_alpha,
            enable_odds_momentum_guard=self.enable_odds_momentum_guard,
            enable_pace_correlated_exotics=self.enable_pace_correlated_exotics,
            enable_market_selectivity_gate=self.enable_market_selectivity_gate,
            max_alpha_total_logit_delta=self.max_alpha_total_logit_delta,
        )
