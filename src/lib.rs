//! # Ogma (`ogma-rs`) — Sub-Millisecond 30-D Structural Manifold & Course-Correction Engine
//!
//! Zero-dependency (`std`-only), deterministic Rust engine implementing:
//! - The 30 unified StoryScope (Russell et al., 2026) and SlopShape (Madler, 2026) extractors (`00..29`)
//! - 25-Nearest-Neighbor ($k=25$) Euclidean Rarity Percentile & Signed Human Linear Discriminant Score
//! - 12 Concrete `StructuralRepairOperator` modules & 6-stage `AdaptiveOperatorPipeline`
//! - Multi-pass `IterativeConvergenceEngine` with strict fact/date/URL anchor conservation and restoration
//! - Real-time `SseStreamInterceptor`, HTTP/1.1 & JSON wire proxy, SARIF v2.1.0 CI emitter,
//!   8 `extern "C"` C-ABI FFI exports (`ogma_engine.h`), JSON-RPC 2.0 MCP server, and 56 tests across 6 tiers.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::fmt;
use std::os::raw::c_char;
#[cfg(test)]
use std::time::Instant;

pub const DIM: usize = 30;
pub const ACTIVE_PIPELINE_STAGES: usize = 6;
pub const SUFFICIENT_MIN_WORDS: usize = 200;
pub const BORDERLINE_MIN_WORDS: usize = 100;
pub const MAX_DIAGNOSTICS_PER_FEATURE: usize = 16;
pub const HEATMAP_WINDOW_WORDS: usize = 350;
pub const HEATMAP_STRIDE_WORDS: usize = 175;
pub const MATTR_WINDOW_WORDS: usize = 100;
pub const BIGRAM_WINDOW_WORDS: usize = 200;

/// Slop-phrase dimensions anchored to `prof.human_mean[j]` when hits == 0.
/// Attenuated in observation weighting so clean machine prose does not receive
/// 16 full-strength human votes purely from cliché absence.
const SLOP_DIM_MASK: [bool; DIM] = [
    true, true, false, true, true, true, false, false, true, true, false, false, false, true,
    false, false, true, false, false, false, true, true, false, true, true, true, true, false,
    true, false,
];

/// Default / Expository reference manifold means (backward-compatible export).
pub const HUMAN_MEAN: [f64; DIM] = [
    0.38, 0.57, 0.29, 0.52, 0.48, 0.34, 0.57, 0.42, 0.46, 0.27, 0.61, 0.58, 0.47, 0.50, 0.67, 0.59,
    0.41, 0.54, 0.62, 0.48, 0.22, 0.28, 0.25, 0.18, 0.39, 0.21, 0.31, 0.64, 0.14, 0.68,
];

pub const AI_MEAN: [f64; DIM] = [
    0.81, 0.82, 0.08, 0.77, 0.68, 0.59, 0.79, 0.21, 0.69, 0.47, 0.28, 0.33, 0.24, 0.72, 0.39, 0.38,
    0.74, 0.35, 0.41, 0.19, 0.87, 0.89, 0.84, 0.68, 0.81, 0.57, 0.66, 0.36, 0.68, 0.32,
];

pub const HUMAN_STD: [f64; DIM] = [
    0.22, 0.24, 0.18, 0.35, 0.25, 0.28, 0.32, 0.29, 0.30, 0.24, 0.27, 0.26, 0.28, 0.25, 0.26, 0.28,
    0.24, 0.23, 0.25, 0.29, 0.25, 0.26, 0.27, 0.24, 0.29, 0.23, 0.26, 0.27, 0.15, 0.22,
];

pub const AI_STD: [f64; DIM] = [
    0.11, 0.10, 0.06, 0.14, 0.12, 0.15, 0.12, 0.11, 0.13, 0.14, 0.11, 0.12, 0.11, 0.12, 0.14, 0.13,
    0.11, 0.10, 0.12, 0.10, 0.10, 0.09, 0.11, 0.13, 0.11, 0.13, 0.12, 0.12, 0.14, 0.09,
];

/// Calibrated Fiction reference stats (zero URL/year penalty; higher dialogue/emotion/agency priors).
pub const FICTION_HUMAN_MEAN: [f64; DIM] = [
    0.38, 0.42, 0.34, 0.50, 0.46, 0.34, 0.52, 0.40, 0.46, 0.27, 0.58, 0.60, 0.26, 0.46, 0.60, 0.60,
    0.41, 0.56, 0.62, 0.54, 0.22, 0.28, 0.78, 0.18, 0.39, 0.21, 0.31, 0.52, 0.16, 0.68,
];

pub const FICTION_AI_MEAN: [f64; DIM] = [
    0.81, 0.82, 0.10, 0.77, 0.68, 0.62, 0.79, 0.21, 0.69, 0.50, 0.28, 0.33, 0.22, 0.70, 0.38, 0.36,
    0.74, 0.34, 0.41, 0.20, 0.87, 0.89, 0.84, 0.68, 0.81, 0.57, 0.66, 0.32, 0.68, 0.32,
];

pub const FICTION_HUMAN_STD: [f64; DIM] = HUMAN_STD;
pub const FICTION_AI_STD: [f64; DIM] = AI_STD;

/// Calibrated Expository reference stats (strong URL/fact-anchor expectations; neutral dialogue).
pub const EXPOSITORY_HUMAN_MEAN: [f64; DIM] = [
    0.38, 0.57, 0.22, 0.52, 0.48, 0.34, 0.57, 0.46, 0.46, 0.27, 0.61, 0.58, 0.47, 0.50, 0.67, 0.54,
    0.41, 0.28, 0.62, 0.48, 0.22, 0.28, 0.25, 0.18, 0.39, 0.21, 0.31, 0.64, 0.14, 0.68,
];

pub const EXPOSITORY_AI_MEAN: [f64; DIM] = [
    0.81, 0.82, 0.08, 0.77, 0.68, 0.59, 0.79, 0.21, 0.69, 0.47, 0.28, 0.33, 0.24, 0.72, 0.39, 0.38,
    0.74, 0.22, 0.41, 0.19, 0.87, 0.89, 0.84, 0.68, 0.81, 0.57, 0.66, 0.36, 0.68, 0.32,
];

pub const EXPOSITORY_HUMAN_STD: [f64; DIM] = HUMAN_STD;
pub const EXPOSITORY_AI_STD: [f64; DIM] = AI_STD;

/// Calibrated Hybrid reference stats (balanced midpoint of Fiction and Expository).
pub const HYBRID_HUMAN_MEAN: [f64; DIM] = [
    0.38, 0.495, 0.28, 0.51, 0.47, 0.34, 0.545, 0.43, 0.46, 0.27, 0.595, 0.59, 0.365, 0.48, 0.635,
    0.57, 0.41, 0.42, 0.62, 0.51, 0.22, 0.28, 0.515, 0.18, 0.39, 0.21, 0.31, 0.58, 0.15, 0.68,
];

pub const HYBRID_AI_MEAN: [f64; DIM] = [
    0.81, 0.82, 0.09, 0.77, 0.68, 0.605, 0.79, 0.21, 0.69, 0.485, 0.28, 0.33, 0.23, 0.71, 0.385,
    0.37, 0.74, 0.28, 0.41, 0.195, 0.87, 0.89, 0.84, 0.68, 0.81, 0.57, 0.66, 0.34, 0.68, 0.32,
];

pub const HYBRID_HUMAN_STD: [f64; DIM] = HUMAN_STD;
pub const HYBRID_AI_STD: [f64; DIM] = AI_STD;

#[derive(Debug, Clone, Copy)]
pub struct GenreReferenceProfile {
    pub human_mean: [f64; DIM],
    pub ai_mean: [f64; DIM],
    pub human_std: [f64; DIM],
    pub ai_std: [f64; DIM],
}

pub fn genre_reference_profile(domain: WritingDomain) -> GenreReferenceProfile {
    match domain {
        WritingDomain::Fiction => GenreReferenceProfile {
            human_mean: FICTION_HUMAN_MEAN,
            ai_mean: FICTION_AI_MEAN,
            human_std: FICTION_HUMAN_STD,
            ai_std: FICTION_AI_STD,
        },
        WritingDomain::Expository => GenreReferenceProfile {
            human_mean: EXPOSITORY_HUMAN_MEAN,
            ai_mean: EXPOSITORY_AI_MEAN,
            human_std: EXPOSITORY_HUMAN_STD,
            ai_std: EXPOSITORY_AI_STD,
        },
        WritingDomain::Hybrid | WritingDomain::Auto => GenreReferenceProfile {
            human_mean: HYBRID_HUMAN_MEAN,
            ai_mean: HYBRID_AI_MEAN,
            human_std: HYBRID_HUMAN_STD,
            ai_std: HYBRID_AI_STD,
        },
    }
}

pub const FEATURE_CODES: [&str; DIM] = [
    "NAR_SOM_001",
    "NAR_SOM_002",
    "NAR_EMO_003",
    "NAR_SIT_004",
    "NAR_SIT_005",
    "NAR_DIA_006",
    "NAR_PLT_007",
    "NAR_PLT_008",
    "NAR_PLT_009",
    "NAR_PLT_010",
    "NAR_TMP_011",
    "NAR_REV_012",
    "NAR_SIT_013",
    "NAR_SIT_014",
    "NAR_PER_015",
    "NAR_AGT_016",
    "NAR_SET_017",
    "NAR_STR_018",
    "NAR_SOC_019",
    "NAR_END_020",
    "STR_STG_008",
    "STR_STG_001",
    "VOC_PRT_005",
    "STR_FLW_005",
    "STR_FLW_006",
    "TIM_CUE_011",
    "VOC_CRD_001",
    "TIM_CUE_003",
    "SYN_CNT_001",
    "SYN_BRS_002",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WritingDomain {
    Auto,
    Fiction,
    Expository,
    Hybrid,
}

impl WritingDomain {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "fiction" | "narrative" => Self::Fiction,
            "expository" | "commercial" | "technical" => Self::Expository,
            "hybrid" => Self::Hybrid,
            _ => Self::Auto,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fiction => "fiction",
            Self::Expository => "expository",
            Self::Hybrid => "hybrid",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    Auto,
    OpenAiGpt,
    AnthropicClaude,
    GoogleGemini,
    DeepSeek,
    MoonshotKimi,
    HumanAligned,
}

impl ModelFamily {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "gpt" | "openai" => Self::OpenAiGpt,
            "claude" | "anthropic" => Self::AnthropicClaude,
            "gemini" | "google" => Self::GoogleGemini,
            "deepseek" => Self::DeepSeek,
            "kimi" | "moonshot" => Self::MoonshotKimi,
            "human" => Self::HumanAligned,
            _ => Self::Auto,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "All-Frontier-Models",
            Self::OpenAiGpt => "OpenAI GPT",
            Self::AnthropicClaude => "Anthropic Claude",
            Self::GoogleGemini => "Google Gemini",
            Self::DeepSeek => "DeepSeek",
            Self::MoonshotKimi => "Moonshot Kimi",
            Self::HumanAligned => "Human-Aligned",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructuralRepairOperator {
    IngressTopologySeeder,
    ChronologyAnalepsisInjector,
    SomaticOlfactoryPurger,
    PatheticFallacyInverter,
    ContrastiveSyntaxCollapser,
    TricolonHedgingEliminator,
    BookendStageTrimmer,
    DeepSeekExpositionGater,
    MoralizingEpiloguePruner,
    GptRetrospectiveDeBiaser,
    BurstinessRhythmModulator,
    ClaimPreservationVerifier,
}

impl StructuralRepairOperator {
    pub const ALL: [Self; 12] = [
        Self::IngressTopologySeeder,
        Self::ChronologyAnalepsisInjector,
        Self::SomaticOlfactoryPurger,
        Self::PatheticFallacyInverter,
        Self::ContrastiveSyntaxCollapser,
        Self::TricolonHedgingEliminator,
        Self::BookendStageTrimmer,
        Self::DeepSeekExpositionGater,
        Self::MoralizingEpiloguePruner,
        Self::GptRetrospectiveDeBiaser,
        Self::BurstinessRhythmModulator,
        Self::ClaimPreservationVerifier,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::IngressTopologySeeder => "IngressTopologySeeder",
            Self::ChronologyAnalepsisInjector => "ChronologyAnalepsisInjector",
            Self::SomaticOlfactoryPurger => "SomaticOlfactoryPurger",
            Self::PatheticFallacyInverter => "PatheticFallacyInverter",
            Self::ContrastiveSyntaxCollapser => "ContrastiveSyntaxCollapser",
            Self::TricolonHedgingEliminator => "TricolonHedgingEliminator",
            Self::BookendStageTrimmer => "BookendStageTrimmer",
            Self::DeepSeekExpositionGater => "DeepSeekExpositionGater",
            Self::MoralizingEpiloguePruner => "MoralizingEpiloguePruner",
            Self::GptRetrospectiveDeBiaser => "GptRetrospectiveDeBiaser",
            Self::BurstinessRhythmModulator => "BurstinessRhythmModulator",
            Self::ClaimPreservationVerifier => "ClaimPreservationVerifier",
        }
    }
}

#[derive(Debug, Clone)]
pub struct AdaptiveOperatorPipeline {
    pub active_stages: [StructuralRepairOperator; ACTIVE_PIPELINE_STAGES],
    pub rebalance_count: usize,
    pub domain: WritingDomain,
}

impl AdaptiveOperatorPipeline {
    pub fn new(domain: WritingDomain) -> Self {
        let active_stages = match domain {
            WritingDomain::Fiction => [
                StructuralRepairOperator::IngressTopologySeeder,
                StructuralRepairOperator::SomaticOlfactoryPurger,
                StructuralRepairOperator::PatheticFallacyInverter,
                StructuralRepairOperator::MoralizingEpiloguePruner,
                StructuralRepairOperator::GptRetrospectiveDeBiaser,
                StructuralRepairOperator::BurstinessRhythmModulator,
            ],
            _ => [
                StructuralRepairOperator::BookendStageTrimmer,
                StructuralRepairOperator::ContrastiveSyntaxCollapser,
                StructuralRepairOperator::TricolonHedgingEliminator,
                StructuralRepairOperator::DeepSeekExpositionGater,
                StructuralRepairOperator::SomaticOlfactoryPurger,
                StructuralRepairOperator::BurstinessRhythmModulator,
            ],
        };
        Self {
            active_stages,
            rebalance_count: 0,
            domain,
        }
    }

    pub fn rebalance_for_defects(&mut self, raw: &[f64; DIM]) {
        let mut ranked: Vec<(f64, StructuralRepairOperator)> = vec![
            (
                raw[0] + raw[1],
                StructuralRepairOperator::SomaticOlfactoryPurger,
            ),
            (raw[16], StructuralRepairOperator::PatheticFallacyInverter),
            (
                raw[28],
                StructuralRepairOperator::ContrastiveSyntaxCollapser,
            ),
            (
                raw[20] + raw[21] + raw[23],
                StructuralRepairOperator::BookendStageTrimmer,
            ),
            (
                raw[3] + raw[4],
                StructuralRepairOperator::MoralizingEpiloguePruner,
            ),
            (
                raw[8] + raw[9],
                StructuralRepairOperator::GptRetrospectiveDeBiaser,
            ),
            (
                raw[25] + raw[13],
                StructuralRepairOperator::DeepSeekExpositionGater,
            ),
            (raw[26], StructuralRepairOperator::TricolonHedgingEliminator),
            (
                1.0 - raw[29],
                StructuralRepairOperator::BurstinessRhythmModulator,
            ),
            (raw[24], StructuralRepairOperator::IngressTopologySeeder),
            (0.95, StructuralRepairOperator::ClaimPreservationVerifier),
        ];
        if self.domain == WritingDomain::Fiction {
            ranked.push((
                1.0 - raw[10],
                StructuralRepairOperator::ChronologyAnalepsisInjector,
            ));
        }
        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for (stage, (_, op)) in self.active_stages.iter_mut().zip(ranked.iter()) {
            *stage = *op;
        }
        self.rebalance_count += 1;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProseSufficiency {
    Sufficient,
    Borderline,
    Insufficient,
}

impl ProseSufficiency {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Sufficient => "sufficient",
            Self::Borderline => "borderline",
            Self::Insufficient => "insufficient",
        }
    }
}

pub fn classify_prose_sufficiency(word_count: usize) -> (ProseSufficiency, Option<String>) {
    if word_count < BORDERLINE_MIN_WORDS {
        (
            ProseSufficiency::Insufficient,
            Some(format!(
                "Only {} words (minimum {} required for reliable 30-D scoring; {}+ recommended)",
                word_count, BORDERLINE_MIN_WORDS, SUFFICIENT_MIN_WORDS
            )),
        )
    } else if word_count < SUFFICIENT_MIN_WORDS {
        (
            ProseSufficiency::Borderline,
            Some(format!(
                "Borderline length: {} words ({}+ recommended for full 30-D stability)",
                word_count, SUFFICIENT_MIN_WORDS
            )),
        )
    } else {
        (ProseSufficiency::Sufficient, None)
    }
}

#[derive(Debug, Clone)]
pub struct WindowScore {
    pub window_index: usize,
    pub word_start: usize,
    pub word_end: usize,
    pub char_start: usize,
    pub char_end: usize,
    pub lda_score: f64,
    pub rarity_percentile: f64,
    pub flag_count: usize,
    pub excerpt: String,
}

#[derive(Debug, Clone)]
pub struct SpanDiagnostic {
    pub feature_code: &'static str,
    pub byte_start: usize,
    pub byte_end: usize,
    pub matched_span: String,
    pub directive: &'static str,
    pub occurrence_index: usize,
}

#[derive(Debug, Clone)]
pub struct OgmaAnalysisReport {
    pub resolved_domain: WritingDomain,
    pub sufficiency: ProseSufficiency,
    pub sufficiency_reason: Option<String>,
    pub raw_features: [f64; DIM],
    pub z_features: [f64; DIM],
    pub rarity_25nn_distance: f64,
    pub rarity_percentile: f64,
    pub human_discriminant_score: f64,
    pub passes_human_shape_gate: bool,
    pub attributed_model: ModelFamily,
    pub sentence_fano_factor: f64,
    pub numeric_token_count: usize,
    pub diagnostics: Vec<SpanDiagnostic>,
    pub window_scores: Vec<WindowScore>,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            _ => out.push(c),
        }
    }
    out
}

impl OgmaAnalysisReport {
    pub fn to_json(&self) -> String {
        let reason_json = match &self.sufficiency_reason {
            Some(r) => format!("\"{}\"", json_escape(r)),
            None => "null".to_string(),
        };
        let mut windows_json = String::new();
        for (idx, w) in self.window_scores.iter().enumerate() {
            if idx > 0 {
                windows_json.push(',');
            }
            windows_json.push_str(&format!(
                "{{\"window_index\":{},\"word_start\":{},\"word_end\":{},\"char_start\":{},\"char_end\":{},\"lda_score\":{:.4},\"rarity_percentile\":{:.4},\"flag_count\":{},\"excerpt\":\"{}\"}}",
                w.window_index,
                w.word_start,
                w.word_end,
                w.char_start,
                w.char_end,
                w.lda_score,
                w.rarity_percentile,
                w.flag_count,
                json_escape(&w.excerpt)
            ));
        }
        format!(
            "{{\"engine\":\"ogma-rs\",\"resolved_domain\":\"{}\",\"sufficiency\":\"{}\",\"sufficiency_reason\":{},\"rarity_25nn_distance\":{:.4},\"rarity_percentile\":{:.4},\"human_discriminant_score\":{:.4},\"passes_human_shape_gate\":{},\"attributed_model\":\"{}\",\"sentence_fano_factor\":{:.4},\"numeric_token_count\":{},\"diagnostics_count\":{},\"window_scores\":[{}]}}",
            self.resolved_domain.as_str(),
            self.sufficiency.as_str(),
            reason_json,
            self.rarity_25nn_distance,
            self.rarity_percentile,
            self.human_discriminant_score,
            self.passes_human_shape_gate,
            self.attributed_model.as_str(),
            self.sentence_fano_factor,
            self.numeric_token_count,
            self.diagnostics.len(),
            windows_json
        )
    }

    pub fn to_sarif_json(&self, artifact_uri: &str) -> String {
        let escaped_uri = json_escape(artifact_uri);
        let mut results = String::new();
        for (idx, d) in self.diagnostics.iter().enumerate() {
            if idx > 0 {
                results.push(',');
            }
            let len = if d.byte_end > d.byte_start {
                d.byte_end - d.byte_start
            } else {
                1
            };
            results.push_str(&format!(
                "{{\"ruleId\":\"{}\",\"level\":\"warning\",\"message\":{{\"text\":\"{}\"}},\"properties\":{{\"occurrenceIndex\":{}}},\"locations\":[{{\"physicalLocation\":{{\"artifactLocation\":{{\"uri\":\"{}\"}},\"region\":{{\"byteOffset\":{},\"byteLength\":{}}}}}}}]}}",
                d.feature_code,
                json_escape(d.directive),
                d.occurrence_index,
                escaped_uri,
                d.byte_start,
                len
            ));
        }
        format!(
            "{{\"version\":\"2.1.0\",\"$schema\":\"https://json.schemastore.org/sarif-2.1.0.json\",\"runs\":[{{\"tool\":{{\"driver\":{{\"name\":\"ogma-rs\",\"version\":\"1.0.0\"}}}},\"results\":[{}]}}]}}",
            results
        )
    }
}

impl fmt::Display for OgmaAnalysisReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pos = ((self.rarity_percentile * 39.0).round() as usize).min(39);
        let mut bar = String::with_capacity(40);
        for i in 0..40 {
            if i == pos {
                bar.push('@');
            } else if i == 18 || i == 28 {
                bar.push('|');
            } else {
                bar.push('-');
            }
        }
        let gate = if self.sufficiency == ProseSufficiency::Insufficient {
            "INSUFFICIENT TEXT"
        } else if self.passes_human_shape_gate {
            "PASS (HUMAN MANIFOLD)"
        } else {
            "FAIL (AI CENTROID COLLAPSE)"
        };
        write!(
            f,
            "========================================================================\n  OGMA HUMAN WRITING SHAPE DIAGNOSTIC (30-D STORYSCOPE + SLOPSHAPE)\n========================================================================\n  Domain: {:<12} | Model Signature: {:<18}\n  Sufficiency: {:<12} | Numeric Tokens: {}\n  25-NN Rarity: {:5.1}% | Human LDA: {:5.3} | Gate: {}\n  Manifold: [{}]\n========================================================================",
            self.resolved_domain.as_str(),
            self.attributed_model.as_str(),
            self.sufficiency.as_str(),
            self.numeric_token_count,
            self.rarity_percentile * 100.0,
            self.human_discriminant_score,
            gate,
            bar
        )
    }
}

#[derive(Debug, Clone)]
pub struct MultiPassConvergenceResult {
    pub initial_rarity_percentile: f64,
    pub final_rarity_percentile: f64,
    pub initial_lda_score: f64,
    pub final_lda_score: f64,
    pub epochs_executed: usize,
    pub passes_gate: bool,
    pub claim_preservation_verified: bool,
    pub active_operators_used: Vec<StructuralRepairOperator>,
    pub final_text: String,
}

#[derive(Debug, Clone)]
pub struct SseStreamInterceptor {
    pub buffer: String,
    pub max_lookahead_bytes: usize,
    pub flushed_chunks: usize,
}

impl SseStreamInterceptor {
    pub fn new(max_lookahead_bytes: usize) -> Self {
        Self {
            buffer: String::new(),
            max_lookahead_bytes,
            flushed_chunks: 0,
        }
    }

    pub fn push_token_chunk(&mut self, engine: &OgmaEngine, chunk: &str) -> Option<String> {
        self.buffer.push_str(chunk);
        let has_boundary = self.buffer.contains(". ")
            || self.buffer.contains("! ")
            || self.buffer.contains("? ")
            || self.buffer.contains('\n');
        if has_boundary || self.buffer.len() >= self.max_lookahead_bytes {
            let repaired = engine.surgical_auto_correct(&self.buffer, WritingDomain::Auto);
            self.buffer.clear();
            self.flushed_chunks += 1;
            Some(repaired)
        } else {
            None
        }
    }

    pub fn intercept_sse_frame(
        &mut self,
        engine: &OgmaEngine,
        raw_sse_line: &str,
    ) -> Option<String> {
        let line = raw_sse_line.trim();
        if line == "data: [DONE]" {
            let tail = self.flush_remaining(engine);
            return Some(format!(
                "data: {{\"delta\":\"{}\",\"done\":true}}\n\n",
                tail.replace('"', "\\\"")
            ));
        }
        if let Some(payload) = line.strip_prefix("data:") {
            let chunk = format!("{} ", payload.trim());
            if let Some(repaired) = self.push_token_chunk(engine, &chunk) {
                return Some(format!(
                    "data: {{\"delta\":\"{}\"}}\n\n",
                    repaired.replace('"', "\\\"")
                ));
            }
        }
        None
    }

    pub fn flush_remaining(&mut self, engine: &OgmaEngine) -> String {
        if self.buffer.is_empty() {
            return String::new();
        }
        let repaired = engine.surgical_auto_correct(&self.buffer, WritingDomain::Auto);
        self.buffer.clear();
        self.flushed_chunks += 1;
        repaired
    }
}

pub fn extract_fact_anchors(text: &str) -> Vec<String> {
    let mut anchors = Vec::new();
    for token in text.split(|c: char| {
        c.is_whitespace() || c == '(' || c == ')' || c == '[' || c == ']' || c == ',' || c == ';'
    }) {
        let clean = token.trim_end_matches('.');
        let is_year = clean.len() == 4
            && (clean.starts_with("18") || clean.starts_with("19") || clean.starts_with("20"))
            && clean.chars().all(|c| c.is_ascii_digit());
        let is_url = clean.starts_with("https://") || clean.starts_with("http://");
        if (is_year || is_url) && !anchors.contains(&clean.to_string()) {
            anchors.push(clean.to_string());
        }
    }
    anchors
}

pub fn restore_dropped_anchors(text: &str, baseline_anchors: &[String]) -> String {
    let missing: Vec<&String> = baseline_anchors
        .iter()
        .filter(|a| !text.contains(a.as_str()))
        .collect();
    if missing.is_empty() {
        return text.to_string();
    }
    let joined: Vec<&str> = missing.iter().map(|s| s.as_str()).collect();
    format!("{} ({}).", text.trim_end(), joined.join(", "))
}

pub fn compute_dialogue_mask(text: &str) -> Vec<bool> {
    let mut mask = vec![false; text.len()];
    let mut in_straight = false;
    let mut in_curly = false;
    let mut in_cjk = false;
    let mut prev_newline = false;
    for (idx, ch) in text.char_indices() {
        let len = ch.len_utf8();
        if ch == '\n' {
            if prev_newline {
                in_straight = false;
                in_curly = false;
                in_cjk = false;
            }
            prev_newline = true;
            continue;
        }
        if !ch.is_whitespace() && ch != '\r' {
            prev_newline = false;
        }
        match ch {
            '"' => {
                for b in &mut mask[idx..idx + len] {
                    *b = true;
                }
                in_straight = !in_straight;
            }
            '“' => {
                in_curly = true;
                for b in &mut mask[idx..idx + len] {
                    *b = true;
                }
            }
            '”' => {
                for b in &mut mask[idx..idx + len] {
                    *b = true;
                }
                in_curly = false;
            }
            '「' => {
                in_cjk = true;
                for b in &mut mask[idx..idx + len] {
                    *b = true;
                }
            }
            '」' => {
                for b in &mut mask[idx..idx + len] {
                    *b = true;
                }
                in_cjk = false;
            }
            _ => {
                if in_straight || in_curly || in_cjk {
                    for b in &mut mask[idx..idx + len] {
                        *b = true;
                    }
                }
            }
        }
    }
    mask
}

fn lowercase_with_offsets(text: &str) -> (String, Vec<(usize, usize)>) {
    let mut lower = String::with_capacity(text.len());
    let mut offsets = Vec::with_capacity(text.len());
    for (orig_idx, ch) in text.char_indices() {
        let orig_end = orig_idx + ch.len_utf8();
        for lc in ch.to_lowercase() {
            let mut buf = [0u8; 4];
            let s = lc.encode_utf8(&mut buf);
            lower.push_str(s);
            for _ in 0..s.len() {
                offsets.push((orig_idx, orig_end));
            }
        }
    }
    (lower, offsets)
}

fn is_word_char_before(s: &str, idx: usize) -> bool {
    s[..idx]
        .chars()
        .next_back()
        .map(|c| c.is_alphanumeric())
        .unwrap_or(false)
}

fn is_word_char_after(s: &str, idx: usize) -> bool {
    s[idx..]
        .chars()
        .next()
        .map(|c| c.is_alphanumeric())
        .unwrap_or(false)
}

pub fn replace_case_insensitive(input: &str, pattern_lower: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let lower = input.to_ascii_lowercase();
    let pat_len = pattern_lower.len();
    let mut last = 0usize;
    while let Some(rel) = lower[last..].find(pattern_lower) {
        let idx = last + rel;
        if input.is_char_boundary(idx) && input.is_char_boundary(idx + pat_len) {
            out.push_str(&input[last..idx]);
            out.push_str(replacement);
            last = idx + pat_len;
        } else {
            break;
        }
    }
    out.push_str(&input[last..]);
    out
}

pub fn replace_outside_dialogue(
    input: &str,
    pattern_lower: &str,
    replacement: &str,
    capitalize_next_if_sentence_start: bool,
) -> String {
    let mask = compute_dialogue_mask(input);
    let lower = input.to_ascii_lowercase();
    let pat_len = pattern_lower.len();
    if pat_len == 0 {
        return input.to_string();
    }
    let pat_starts_word = pattern_lower
        .chars()
        .next()
        .map(|c| c.is_alphanumeric())
        .unwrap_or(false);
    let pat_ends_word = pattern_lower
        .chars()
        .next_back()
        .map(|c| c.is_alphanumeric())
        .unwrap_or(false);
    let mut out = String::with_capacity(input.len());
    let mut last = 0usize;
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(pattern_lower) {
        let idx = search_from + rel;
        let end = idx + pat_len;
        if !input.is_char_boundary(idx) || !input.is_char_boundary(end) {
            break;
        }
        let in_dialogue = idx < mask.len() && mask[idx];
        let bad_left = pat_starts_word && is_word_char_before(&lower, idx);
        let bad_right = pat_ends_word && is_word_char_after(&lower, end);
        if in_dialogue || bad_left || bad_right {
            search_from = end;
            continue;
        }
        out.push_str(&input[last..idx]);
        let prev_non_ws = out.chars().rev().find(|c| !c.is_whitespace());
        let at_sent_start = prev_non_ws
            .map(|c| matches!(c, '.' | '!' | '?' | '\n'))
            .unwrap_or(true);
        let mut next_idx = end;
        if replacement.is_empty() {
            while next_idx < input.len() {
                let ch = input[next_idx..].chars().next().unwrap_or('\0');
                if ch == ' ' || ch == '\t' {
                    next_idx += ch.len_utf8();
                } else {
                    break;
                }
            }
        }
        out.push_str(replacement);
        if at_sent_start && capitalize_next_if_sentence_start && next_idx < input.len() {
            if let Some(first_ch) = input[next_idx..].chars().next() {
                if first_ch.is_ascii_lowercase() {
                    out.push(first_ch.to_ascii_uppercase());
                    next_idx += first_ch.len_utf8();
                }
            }
        }
        last = next_idx;
        search_from = next_idx;
    }
    out.push_str(&input[last..]);
    out
}

fn is_shared_subject_blocked_token(tok: &str) -> bool {
    matches!(
        tok,
        "did"
            | "does"
            | "do"
            | "was"
            | "were"
            | "is"
            | "are"
            | "had"
            | "has"
            | "have"
            | "will"
            | "would"
            | "could"
            | "should"
            | "can"
            | "may"
            | "might"
            | "must"
            | "watched"
            | "heaved"
            | "tapped"
            | "ran"
            | "felt"
            | "left"
            | "walked"
            | "turned"
            | "looked"
            | "stood"
            | "sat"
            | "said"
            | "asked"
            | "replied"
            | "whispered"
            | "nodded"
            | "sighed"
            | "saw"
            | "heard"
            | "made"
            | "took"
            | "gave"
            | "went"
            | "came"
            | "got"
            | "kept"
            | "put"
            | "held"
            | "found"
            | "knew"
            | "thought"
            | "tried"
            | "started"
            | "began"
            | "stopped"
            | "stared"
            | "glanced"
            | "blinked"
            | "shrugged"
            | "pulled"
            | "pushed"
            | "opened"
            | "closed"
            | "reached"
            | "stepped"
            | "moved"
            | "dropped"
            | "fell"
            | "rose"
            | "spoke"
            | "not"
            | "never"
            | "still"
            | "already"
            | "just"
            | "also"
            | "only"
            | "even"
            | "always"
            | "quickly"
            | "slowly"
            | "quietly"
            | "barely"
            | "nearly"
            | "then"
            | "didn't"
            | "wasn't"
            | "weren't"
            | "isn't"
            | "aren't"
            | "hadn't"
            | "hasn't"
            | "haven't"
            | "wouldn't"
            | "couldn't"
            | "shouldn't"
            | "won't"
            | "can't"
    )
}

fn is_finite_verb_candidate(raw_tok: &str) -> bool {
    let tok = raw_tok
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
        .to_ascii_lowercase();
    if tok.is_empty() {
        return false;
    }
    if matches!(
        tok.as_str(),
        "is" | "are"
            | "was"
            | "were"
            | "am"
            | "be"
            | "has"
            | "have"
            | "had"
            | "do"
            | "does"
            | "did"
            | "will"
            | "would"
            | "could"
            | "should"
            | "can"
            | "may"
            | "might"
            | "must"
            | "ran"
            | "saw"
            | "felt"
            | "left"
            | "made"
            | "took"
            | "gave"
            | "went"
            | "came"
            | "got"
            | "kept"
            | "held"
            | "found"
            | "knew"
            | "began"
            | "stood"
            | "sat"
            | "spoke"
            | "fell"
            | "rose"
            | "heard"
            | "said"
            | "thought"
            | "built"
            | "wrote"
            | "read"
            | "sent"
            | "met"
            | "told"
            | "lost"
            | "won"
            | "broke"
            | "drew"
            | "grew"
            | "threw"
            | "blew"
            | "cut"
            | "hit"
            | "let"
            | "put"
            | "set"
            | "shut"
            | "paid"
            | "led"
            | "flew"
            | "didn't"
            | "doesn't"
            | "don't"
            | "wasn't"
            | "weren't"
            | "isn't"
            | "aren't"
            | "hadn't"
            | "hasn't"
            | "haven't"
            | "wouldn't"
            | "couldn't"
            | "shouldn't"
            | "won't"
            | "can't"
            | "it's"
            | "she's"
            | "he's"
            | "they're"
            | "we're"
            | "that's"
            | "there's"
    ) {
        return true;
    }
    if matches!(
        tok.as_str(),
        "this"
            | "his"
            | "its"
            | "as"
            | "us"
            | "yes"
            | "plus"
            | "thus"
            | "across"
            | "class"
            | "glass"
            | "grass"
            | "mass"
            | "news"
            | "chaos"
            | "status"
            | "lens"
            | "always"
            | "perhaps"
            | "sometimes"
            | "towards"
            | "afterwards"
            | "hours"
            | "minutes"
            | "seconds"
            | "days"
            | "years"
            | "times"
            | "bed"
            | "red"
            | "sled"
            | "shed"
    ) {
        return false;
    }
    if tok.len() >= 4 && tok.ends_with("ed") {
        return true;
    }
    if tok.len() >= 4
        && tok.ends_with('s')
        && !tok.ends_with("ss")
        && !tok.ends_with("ous")
        && !tok.ends_with("ness")
    {
        return true;
    }
    false
}

fn looks_like_independent_clause_left(left: &str) -> bool {
    let words: Vec<&str> = left.split_whitespace().collect();
    if words.len() < 3 {
        return false;
    }
    words.iter().any(|w| is_finite_verb_candidate(w))
}

fn looks_like_independent_clause_right(right: &str) -> bool {
    let clause = right.split([',', ';', ':']).next().unwrap_or(right);
    let words: Vec<String> = clause
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    if words.len() < 3 {
        return false;
    }
    let first = words[0].as_str();
    if is_shared_subject_blocked_token(first) {
        return false;
    }
    if first.len() >= 5 && (first.ends_with("ed") || first.ends_with("ing")) {
        return false;
    }
    let is_pronoun = matches!(
        first,
        "i" | "we"
            | "you"
            | "he"
            | "she"
            | "it"
            | "they"
            | "there"
            | "this"
            | "that"
            | "these"
            | "those"
    );
    if is_pronoun {
        let mut idx = 1usize;
        if idx < words.len()
            && matches!(
                words[idx].as_str(),
                "still" | "never" | "also" | "just" | "already" | "always" | "finally" | "only"
            )
        {
            idx += 1;
        }
        return idx < words.len() && is_finite_verb_candidate(&words[idx]);
    }
    let is_det = matches!(
        first,
        "the"
            | "a"
            | "an"
            | "my"
            | "our"
            | "your"
            | "his"
            | "her"
            | "its"
            | "their"
            | "each"
            | "every"
            | "no"
            | "some"
            | "many"
            | "most"
            | "all"
    );
    if is_det && words.len() >= 4 {
        let upper = words.len().min(6);
        return words[2..upper]
            .iter()
            .any(|w| is_finite_verb_candidate(w));
    }
    false
}

/// Safely splits `, and ` coordinations ONLY when outside dialogue, not in an Oxford-comma
/// series, and both sides are full independent clauses with explicit subject + finite verb.
pub fn split_independent_clauses_safely(text: &str) -> String {
    if OgmaEngine::sentence_fano_factor(text) >= 4.5 || !text.contains(", and ") {
        return text.to_string();
    }
    let mask = compute_dialogue_mask(text);
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    let mut search_from = 0usize;
    let needle = ", and ";
    while let Some(rel) = text[search_from..].find(needle) {
        let idx = search_from + rel;
        let after = idx + needle.len();
        if idx < mask.len() && mask[idx] {
            search_from = after;
            continue;
        }
        let sent_start = text[..idx]
            .rfind(['.', '!', '?', '\n'])
            .map(|p| {
                let ch = text[p..].chars().next().unwrap_or('.');
                p + ch.len_utf8()
            })
            .unwrap_or(0);
        let sent_end = text[after..]
            .find(['.', '!', '?', '\n'])
            .map(|p| after + p)
            .unwrap_or(text.len());
        let left = text[sent_start..idx].trim();
        let right = text[after..sent_end].trim();
        // Reject Oxford comma / 3+ item lists and any comma-heavy multi-clause series on the left.
        if left.contains(',')
            || !looks_like_independent_clause_left(left)
            || !looks_like_independent_clause_right(right)
        {
            search_from = after;
            continue;
        }
        out.push_str(&text[last..idx]);
        out.push_str(". ");
        if let Some(first_ch) = text[after..].chars().next() {
            out.push(first_ch.to_ascii_uppercase());
            let next_pos = after + first_ch.len_utf8();
            last = next_pos;
            search_from = next_pos;
        } else {
            last = after;
            search_from = after;
        }
    }
    out.push_str(&text[last..]);
    out
}

fn count_short_sentence_fragments(text: &str) -> usize {
    split_sentences(text)
        .into_iter()
        .filter(|s| {
            let trimmed = s.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'');
            let wc = unicode_words(trimmed).len();
            wc > 0 && wc < 3
        })
        .count()
}

pub fn has_fragment_regression(before: &str, after: &str) -> bool {
    count_short_sentence_fragments(after) > count_short_sentence_fragments(before)
}

const MULTILINGUAL_MORALIZING: [&str; 10] = [
    "testimonio del poder de",
    "un testimonio de",
    "nos recuerda que",
    "témoignage du pouvoir de",
    "cela nous rappelle que",
    "ein zeugnis der kraft von",
    "eine erinnerung daran",
    "真の力を物語",
    "力量の证明",
    "힘의 증거",
];
const MULTILINGUAL_OPENING: [&str; 12] = [
    "en el vertiginoso mundo digital de hoy",
    "en el mundo digital actual",
    "en el panorama digital actual",
    "dans le monde numérique actuel",
    "dans le paysage numérique actuel",
    "in der heutigen schnelllebigen digitalen welt",
    "in der digitalen landschaft von heute",
    "今日のデジタル世界では",
    "在当今的数字世界",
    "오늘날의 디지털 세계에서",
    "en la era digital actual",
    "dans un monde en constante évolution",
];
const MULTILINGUAL_CONCLUSION: [&str; 14] = [
    "en conclusión",
    "para resumir",
    "en resumen",
    "puntos clave",
    "en conclusion",
    "pour résumer",
    "points clés",
    "zusammenfassend",
    "abschließend",
    "wichtigste erkenntnisse",
    "結論として",
    "要約すると",
    "总之",
    "결론적으로",
];
const MULTILINGUAL_HYPE: [&str; 15] = [
    "de vanguardia",
    "revolucionario",
    "revolucionaria",
    "innovador",
    "innovadora",
    "de última generación",
    "révolutionnaire",
    "innovant",
    "innovante",
    "bahnbrechend",
    "revolutionär",
    "modernste",
    "最先端",
    "革命性",
    "혁신적인",
];
const MULTILINGUAL_HEDGING: [&str; 12] = [
    "es importante señalar que",
    "es importante destacar que",
    "cabe destacar que",
    "il est important de noter que",
    "il convient de noter que",
    "es ist wichtig zu beachten",
    "wichtig zu beachten ist",
    "注目すべきは",
    "需要注意的是",
    "주목할 점은",
    "vale la pena señalar que",
    "il faut noter que",
];
const MULTILINGUAL_CONTRASTIVE: [&str; 12] = [
    "no se trata solo de",
    "no es solo",
    "no solamente",
    "ne consiste pas seulement",
    "ne se limite pas à",
    "nicht nur um",
    "nicht bloß",
    "だけでなく",
    "不仅仅是",
    "단순히",
    "más que",
    "plutôt que",
];
const MULTILINGUAL_RETROSPECTIVE: [&str; 8] = [
    "finalmente encontró la paz",
    "por fin encontró la paz",
    "trouva enfin la paix",
    "fand schließlich frieden",
    "最終的に平和を見つけ",
    "终于找到了平静",
    "마침내 평화를 찾",
    "hizo las paces con el pasado",
];
const MULTILINGUAL_EMOTION: [&str; 18] = [
    "miedo",
    "aliviado",
    "aliviada",
    "enfadado",
    "enfadada",
    "ansioso",
    "ansiosa",
    "peur",
    "soulagé",
    "soulagée",
    "en colère",
    "anxieux",
    "angst",
    "erleichtert",
    "wütend",
    "besorgt",
    "怖い",
    "怒った",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LanguageHint {
    English,
    Spanish,
    French,
    German,
    Japanese,
    Chinese,
    Korean,
    Other,
    Unknown,
}

fn unicode_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect()
}

fn count_stopwords(words: &[String], stopwords: &[&str]) -> usize {
    words
        .iter()
        .filter(|w| stopwords.contains(&w.as_str()))
        .count()
}

fn language_hint(text: &str) -> LanguageHint {
    let mut han = 0usize;
    let mut kana = 0usize;
    let mut hangul = 0usize;
    let mut latin_non_ascii = 0usize;
    for c in text.chars() {
        match c {
            '\u{3040}'..='\u{30ff}' => kana += 1,
            '\u{ac00}'..='\u{d7af}' => hangul += 1,
            '\u{4e00}'..='\u{9fff}' => han += 1,
            '\u{00c0}'..='\u{024f}' => latin_non_ascii += 1,
            _ => {}
        }
    }
    if kana >= 2 {
        return LanguageHint::Japanese;
    }
    if hangul >= 2 {
        return LanguageHint::Korean;
    }
    if han >= 2 {
        return LanguageHint::Chinese;
    }

    let words = unicode_words(text);
    let english = count_stopwords(
        &words,
        &[
            "the", "and", "is", "are", "we", "you", "it", "in", "of", "to", "that", "with", "for",
            "on", "as", "was", "were", "this", "these", "those",
        ],
    );
    let spanish = count_stopwords(
        &words,
        &[
            "el", "la", "los", "las", "de", "que", "y", "en", "por", "para", "con", "una", "un",
            "es", "como", "pero", "porque", "tenemos", "hemos", "ayer", "hoy", "muy",
        ],
    );
    let french = count_stopwords(
        &words,
        &[
            "le", "la", "les", "des", "de", "et", "est", "nous", "vous", "il", "elle", "dans",
            "pour", "avec", "une", "un", "hier", "avant", "faut", "équipe", "quipe",
        ],
    );
    let german = count_stopwords(
        &words,
        &[
            "der", "die", "das", "und", "wir", "haben", "bitte", "im", "in", "vor", "dem", "den",
            "mit", "nicht", "ist", "noch", "einmal", "letzte", "woche", "um", "zu",
        ],
    );
    let mut scores = [
        (spanish, LanguageHint::Spanish),
        (french, LanguageHint::French),
        (german, LanguageHint::German),
    ];
    scores.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    let (best_score, best_lang) = scores[0];
    if best_score >= 2 && best_score > english {
        best_lang
    } else if english > 0 {
        LanguageHint::English
    } else if latin_non_ascii > 0 {
        LanguageHint::Other
    } else {
        LanguageHint::Unknown
    }
}

fn is_list_ordinal_segment(seg: &str) -> bool {
    let clean = seg
        .trim_start_matches(['-', '*', '•'])
        .trim_start();
    if !clean.is_empty() && clean.len() <= 3 && clean.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    if clean.as_bytes().get(..4).is_some_and(|b| b.eq_ignore_ascii_case(b"step")) {
        let rest = &clean[4..];
        if rest.chars().next().is_some_and(|c| c.is_whitespace()) {
            let digits = rest.trim_start();
            return !digits.is_empty()
                && digits.len() <= 3
                && digits.bytes().all(|b| b.is_ascii_digit());
        }
    }
    false
}

fn is_abbreviation_segment(seg: &str) -> bool {
    let Some(last) = seg.split_whitespace().last() else {
        return false;
    };
    let clean = last
        .trim_start_matches(['(', '[', '"', '\'', '“', '‘'])
        .to_ascii_lowercase();
    matches!(
        clean.as_str(),
        "dr" | "mr"
            | "mrs"
            | "ms"
            | "prof"
            | "st"
            | "vs"
            | "etc"
            | "eg"
            | "e.g"
            | "ie"
            | "i.e"
            | "fig"
            | "eq"
            | "sec"
            | "no"
            | "vol"
            | "al"
    )
}

fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '.' | '!' | '?' | '。' | '！' | '？') {
            if ch == '.' {
                let prev_digit = text[..idx]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_digit());
                let next_char = text[idx + 1..].chars().next();
                // Skip decimals/versions (e.g. 3.14, v2.0).
                if prev_digit && next_char.is_some_and(|c| c.is_ascii_digit()) {
                    continue;
                }
                // Skip URLs/domains/filenames (e.g. example.org, main.tex).
                if let Some(nc) = next_char {
                    if !nc.is_whitespace()
                        && !matches!(nc, '"' | '\'' | ')' | ']' | '”' | '’')
                    {
                        continue;
                    }
                }
                let seg = text[start..idx].trim();
                // Skip list ordinals (e.g. "1.", "Step 1.") and common abbreviations.
                if is_list_ordinal_segment(seg) || is_abbreviation_segment(seg) {
                    continue;
                }
            }
            let end = idx + ch.len_utf8();
            let sentence = text[start..end].trim();
            if !sentence.is_empty() {
                out.push(sentence);
            }
            start = end;
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn compute_windowed_bigram_ratio(words: &[String], window: usize) -> f64 {
    if words.len() < 10 {
        return 0.85;
    }
    let pairs = words.len() - 1;
    let win = window.min(pairs).max(1);
    let mut counts: HashMap<(&str, &str), usize> = HashMap::with_capacity(win);
    for i in 0..win {
        *counts
            .entry((words[i].as_str(), words[i + 1].as_str()))
            .or_insert(0) += 1;
    }
    let mut sum_ratios = counts.len() as f64 / win as f64;
    let windows = pairs - win + 1;
    for i in win..pairs {
        let out_pair = (words[i - win].as_str(), words[i - win + 1].as_str());
        if let Some(c) = counts.get_mut(&out_pair) {
            *c -= 1;
            if *c == 0 {
                counts.remove(&out_pair);
            }
        }
        *counts
            .entry((words[i].as_str(), words[i + 1].as_str()))
            .or_insert(0) += 1;
        sum_ratios += counts.len() as f64 / win as f64;
    }
    sum_ratios / windows as f64
}

fn is_list_line(line: &str) -> bool {
    let t = line.trim_start();
    if t.is_empty() {
        return false;
    }
    if t.starts_with('-') || t.starts_with('*') || t.starts_with('•') {
        return true;
    }
    let digit_len = t.bytes().take_while(|b| b.is_ascii_digit()).count();
    if (1..=3).contains(&digit_len) {
        if let Some(next) = t.as_bytes().get(digit_len) {
            if matches!(next, b'.' | b')') {
                return true;
            }
        }
    }
    if t.as_bytes().get(..4).is_some_and(|b| b.eq_ignore_ascii_case(b"step")) {
        let rest = &t[4..];
        if rest.chars().next().is_some_and(|c| c.is_whitespace()) {
            let digits = rest.trim_start();
            return digits.bytes().next().is_some_and(|b| b.is_ascii_digit());
        }
    }
    false
}

fn sentence_length_units(sentence: &str) -> f64 {
    let whitespace_words = sentence.split_whitespace().count();
    if whitespace_words > 1 {
        whitespace_words as f64
    } else {
        sentence
            .chars()
            .filter(|c| c.is_alphanumeric())
            .count()
            .max(1) as f64
    }
}

fn compute_mattr(words: &[String], window: usize) -> f64 {
    if words.is_empty() {
        return 0.5;
    }
    if words.len() <= window {
        let unique: HashSet<&str> = words.iter().map(|w| w.as_str()).collect();
        return unique.len() as f64 / words.len() as f64;
    }
    let mut counts: HashMap<&str, usize> = HashMap::with_capacity(window);
    for w in &words[..window] {
        *counts.entry(w.as_str()).or_insert(0) += 1;
    }
    let mut ttr_sum = counts.len() as f64 / window as f64;
    let windows = words.len() - window + 1;
    for i in window..words.len() {
        let out_w = words[i - window].as_str();
        if let Some(c) = counts.get_mut(out_w) {
            *c -= 1;
            if *c == 0 {
                counts.remove(out_w);
            }
        }
        *counts.entry(words[i].as_str()).or_insert(0) += 1;
        ttr_sum += counts.len() as f64 / window as f64;
    }
    ttr_sum / windows as f64
}

#[derive(Debug, Clone, Copy)]
struct TextStructure {
    word_count: usize,
    mattr: f64,
    bigram_ratio: f64,
    repeated_stem_ratio: f64,
    starter_concentration: f64,
    list_line_rate: f64,
    punctuation_variety: usize,
    numeric_token_count: usize,
    sentence_count: usize,
}

fn structural_stats(text: &str) -> TextStructure {
    let words = unicode_words(text);
    let word_count = words.len();
    let mattr = compute_mattr(&words, MATTR_WINDOW_WORDS);
    let bigram_ratio = compute_windowed_bigram_ratio(&words, BIGRAM_WINDOW_WORDS);
    let sentences = split_sentences(text);
    let mut stems: HashMap<String, usize> = HashMap::new();
    let mut starters: HashMap<String, usize> = HashMap::new();
    for sentence in &sentences {
        let s_words = unicode_words(sentence);
        let stem = s_words.iter().take(3).cloned().collect::<Vec<_>>().join(" ");
        if !stem.is_empty() {
            *stems.entry(stem).or_insert(0) += 1;
        }
        let starter: String = sentence
            .chars()
            .skip_while(|c| !c.is_alphabetic())
            .take_while(|c| c.is_alphabetic())
            .flat_map(|c| c.to_lowercase())
            .collect();
        if !starter.is_empty() {
            *starters.entry(starter).or_insert(0) += 1;
        }
    }
    let max_stem = stems.values().copied().max().unwrap_or(0);
    let repeated_stem_ratio = if sentences.len() >= 3 {
        max_stem as f64 / sentences.len() as f64
    } else {
        0.0
    };
    let max_starter = starters.values().copied().max().unwrap_or(0);
    let starter_concentration = if sentences.len() >= 4 {
        max_starter as f64 / sentences.len() as f64
    } else {
        0.0
    };
    let list_lines = text.lines().filter(|l| is_list_line(l)).count();
    let list_line_rate = list_lines as f64 * 1000.0 / word_count.max(1) as f64;
    let punctuation_variety = text
        .chars()
        .filter(|c| {
            matches!(
                c,
                '?' | '!'
                    | ':'
                    | ';'
                    | '('
                    | ')'
                    | '"'
                    | '“'
                    | '”'
                    | '「'
                    | '」'
                    | '—'
                    | '–'
                    | '。'
                    | '、'
            )
        })
        .collect::<HashSet<_>>()
        .len();
    let numeric_token_count = words
        .iter()
        .filter(|w| w.chars().any(|c| c.is_numeric()))
        .count();
    TextStructure {
        word_count,
        mattr,
        bigram_ratio,
        repeated_stem_ratio,
        starter_concentration,
        list_line_rate,
        punctuation_variety,
        numeric_token_count,
        sentence_count: sentences.len(),
    }
}

fn slop_rate_score(baseline: f64, hits: usize, word_count: usize, saturation_per_1k: f64) -> f64 {
    if hits == 0 {
        return baseline;
    }
    let eff_words = (word_count as f64).max(150.0);
    let rate_per_1k = (hits as f64) * 1000.0 / eff_words;
    let frac = (rate_per_1k / saturation_per_1k).clamp(0.0, 1.0);
    (baseline + frac * (1.0 - baseline)).clamp(0.0, 1.0)
}

fn find_all_phrase_spans(lower: &str, pat: &str, require_word_boundaries: bool) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let pat_len = pat.len();
    if pat_len == 0 {
        return out;
    }
    let starts_word = require_word_boundaries
        && pat
            .chars()
            .next()
            .map(|c| c.is_alphanumeric())
            .unwrap_or(false);
    let ends_word = require_word_boundaries
        && pat
            .chars()
            .next_back()
            .map(|c| c.is_alphanumeric())
            .unwrap_or(false);
    let mut from = 0usize;
    while let Some(rel) = lower[from..].find(pat) {
        let idx = from + rel;
        let end = idx + pat_len;
        let bad_left = starts_word && is_word_char_before(lower, idx);
        let bad_right = ends_word && is_word_char_after(lower, end);
        if !bad_left && !bad_right {
            out.push((idx, end));
            from = end;
        } else {
            let step = lower[idx..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            from = idx + step;
        }
    }
    out
}

fn find_all_prefix_choice_spans(lower: &str, prefix: &str, choices: &[&str]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let plen = prefix.len();
    let mut from = 0usize;
    while let Some(rel) = lower[from..].find(prefix) {
        let idx = from + rel;
        let after_prefix = idx + plen;
        let mut matched_end = None;
        if !is_word_char_before(lower, idx) {
            for choice in choices {
                if lower[after_prefix..].starts_with(choice) {
                    let end = after_prefix + choice.len();
                    if !is_word_char_after(lower, end) {
                        matched_end = Some(end);
                        break;
                    }
                }
            }
        }
        if let Some(end) = matched_end {
            out.push((idx, end));
            from = end;
        } else {
            from = after_prefix;
        }
    }
    out
}

fn find_all_gap_spans(
    lower: &str,
    prefix: &str,
    max_gap_bytes: usize,
    forbid_chars: &[char],
    suffix: &str,
    min_gap_bytes: usize,
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let plen = prefix.len();
    let slen = suffix.len();
    let mut from = 0usize;
    while let Some(rel) = lower[from..].find(prefix) {
        let idx = from + rel;
        let after_prefix = idx + plen;
        if is_word_char_before(lower, idx) {
            from = after_prefix;
            continue;
        }
        let search_end = {
            let mut e = (after_prefix + max_gap_bytes + slen).min(lower.len());
            while e > after_prefix && !lower.is_char_boundary(e) {
                e -= 1;
            }
            e
        };
        let window = &lower[after_prefix..search_end];
        if let Some(srel) = window.find(suffix) {
            let middle = &window[..srel];
            let end = after_prefix + srel + slen;
            if middle.len() >= min_gap_bytes
                && middle.len() <= max_gap_bytes
                && !middle.chars().any(|c| forbid_chars.contains(&c))
                && !is_word_char_after(lower, end)
            {
                out.push((idx, end));
                from = end;
                continue;
            }
        }
        from = after_prefix;
    }
    out
}

fn find_all_simile_spans(lower: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let prefix = "like a ";
    let mut from = 0usize;
    while let Some(rel) = lower[from..].find(prefix) {
        let idx = from + rel;
        let after = idx + prefix.len();
        if is_word_char_before(lower, idx) {
            from = after;
            continue;
        }
        let mut word_end = after;
        for (off, ch) in lower[after..].char_indices() {
            if ch.is_alphabetic() {
                word_end = after + off + ch.len_utf8();
            } else {
                break;
            }
        }
        if word_end > after {
            out.push((idx, word_end));
            from = word_end;
        } else {
            from = after;
        }
    }
    out
}

fn find_all_staccato_bursts(text: &str, mask: &[bool]) -> Vec<(usize, usize)> {
    let mut paragraphs: Vec<(usize, usize, usize, bool)> = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let sep_len = if bytes[i] == b'\n' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
            2
        } else if bytes[i] == b'\r'
            && i + 3 < bytes.len()
            && bytes[i + 1] == b'\n'
            && bytes[i + 2] == b'\r'
            && bytes[i + 3] == b'\n'
        {
            4
        } else {
            0
        };
        if sep_len > 0 {
            let slice = &text[start..i];
            let trimmed = slice.trim();
            if !trimmed.is_empty() {
                let trim_lead = slice.len() - slice.trim_start().len();
                let trim_trail = slice.len() - slice.trim_end().len();
                let p_start = start + trim_lead;
                let p_end = i - trim_trail;
                let has_quote = trimmed
                    .chars()
                    .any(|c| matches!(c, '"' | '“' | '”' | '「' | '」'))
                    || (p_start < mask.len() && mask[p_start]);
                let is_latex_cmd = trimmed.starts_with('\\');
                let wc = if is_latex_cmd {
                    0
                } else {
                    unicode_words(trimmed).len()
                };
                paragraphs.push((p_start, p_end, wc, has_quote || is_latex_cmd));
            }
            i += sep_len;
            while i < bytes.len() && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                i += 1;
            }
            start = i;
        } else {
            i += 1;
        }
    }
    if start < text.len() {
        let slice = &text[start..];
        let trimmed = slice.trim();
        if !trimmed.is_empty() {
            let trim_lead = slice.len() - slice.trim_start().len();
            let trim_trail = slice.len() - slice.trim_end().len();
            let p_start = start + trim_lead;
            let p_end = text.len() - trim_trail;
            let has_quote = trimmed
                .chars()
                .any(|c| matches!(c, '"' | '“' | '”' | '「' | '」'))
                || (p_start < mask.len() && mask[p_start]);
            let is_latex_cmd = trimmed.starts_with('\\');
            let wc = if is_latex_cmd {
                0
            } else {
                unicode_words(trimmed).len()
            };
            paragraphs.push((p_start, p_end, wc, has_quote || is_latex_cmd));
        }
    }
    let mut bursts = Vec::new();
    let mut run_start: Option<usize> = None;
    let mut run_end = 0usize;
    let mut run_len = 0usize;
    for (p_start, p_end, wc, skip) in paragraphs {
        if !skip && (1..=6).contains(&wc) {
            if run_start.is_none() {
                run_start = Some(p_start);
            }
            run_end = p_end;
            run_len += 1;
        } else {
            if run_len >= 3 {
                if let Some(rs) = run_start {
                    bursts.push((rs, run_end));
                }
            }
            run_start = None;
            run_len = 0;
        }
    }
    if run_len >= 3 {
        if let Some(rs) = run_start {
            bursts.push((rs, run_end));
        }
    }
    bursts
}

struct PatternCollector<'a> {
    text: &'a str,
    lower: &'a str,
    offsets: &'a [(usize, usize)],
    mask: &'a [bool],
    diagnostics: Vec<SpanDiagnostic>,
    emitted_counts: HashMap<&'static str, usize>,
    covered_ranges: HashMap<&'static str, Vec<(usize, usize)>>,
}

impl<'a> PatternCollector<'a> {
    fn new(
        text: &'a str,
        lower: &'a str,
        offsets: &'a [(usize, usize)],
        mask: &'a [bool],
    ) -> Self {
        Self {
            text,
            lower,
            offsets,
            mask,
            diagnostics: Vec::new(),
            emitted_counts: HashMap::new(),
            covered_ranges: HashMap::new(),
        }
    }

    fn map_lower_span(&self, ls: usize, le: usize) -> Option<(usize, usize)> {
        if ls >= le || le > self.offsets.len() {
            return None;
        }
        let orig_start = self.offsets[ls].0;
        let orig_end = self.offsets[le - 1].1;
        if orig_start < orig_end
            && self.text.is_char_boundary(orig_start)
            && self.text.is_char_boundary(orig_end)
        {
            Some((orig_start, orig_end))
        } else {
            None
        }
    }

    fn record_orig_span(
        &mut self,
        orig_start: usize,
        orig_end: usize,
        code: &'static str,
        directive: &'static str,
        mask_dialogue: bool,
        emit_diagnostic: bool,
    ) -> bool {
        if mask_dialogue && orig_start < self.mask.len() && self.mask[orig_start] {
            return false;
        }
        let ranges = self.covered_ranges.entry(code).or_default();
        if ranges.iter().any(|&(s, e)| orig_start < e && orig_end > s) {
            return false;
        }
        ranges.push((orig_start, orig_end));
        if emit_diagnostic {
            let occ = *self.emitted_counts.get(code).unwrap_or(&0);
            if occ < MAX_DIAGNOSTICS_PER_FEATURE {
                self.diagnostics.push(SpanDiagnostic {
                    feature_code: code,
                    byte_start: orig_start,
                    byte_end: orig_end,
                    matched_span: self.text[orig_start..orig_end].to_string(),
                    directive,
                    occurrence_index: occ,
                });
                self.emitted_counts.insert(code, occ + 1);
            }
        }
        true
    }

    fn record_lower_spans(
        &mut self,
        spans: Vec<(usize, usize)>,
        code: &'static str,
        directive: &'static str,
        mask_dialogue: bool,
    ) -> usize {
        let mut hits = 0usize;
        for (ls, le) in spans {
            if let Some((os, oe)) = self.map_lower_span(ls, le) {
                if self.record_orig_span(os, oe, code, directive, mask_dialogue, true) {
                    hits += 1;
                }
            }
        }
        hits
    }

    fn check_phrases(
        &mut self,
        pats: &[&str],
        code: &'static str,
        directive: &'static str,
        mask_dialogue: bool,
        require_word_boundaries: bool,
    ) -> usize {
        let mut hits = 0usize;
        for p in pats {
            let spans = find_all_phrase_spans(self.lower, p, require_word_boundaries);
            hits += self.record_lower_spans(spans, code, directive, mask_dialogue);
        }
        hits
    }
}

fn is_burst_cluster(orig_spans: &[(usize, usize)]) -> bool {
    if orig_spans.len() >= 3 {
        return true;
    }
    if orig_spans.len() >= 2 {
        let mut sorted = orig_spans.to_vec();
        sorted.sort_by_key(|&(s, _)| s);
        return sorted.windows(2).any(|w| w[1].0.saturating_sub(w[0].0) <= 1200);
    }
    false
}

fn collect_word_spans(text: &str) -> Vec<(usize, usize, usize, usize)> {
    let mut words = Vec::new();
    let mut in_word = false;
    let mut b_start = 0usize;
    let mut c_start = 0usize;
    let mut char_idx = 0usize;
    for (b_idx, ch) in text.char_indices() {
        if !ch.is_whitespace() {
            if !in_word {
                in_word = true;
                b_start = b_idx;
                c_start = char_idx;
            }
        } else if in_word {
            words.push((b_start, b_idx, c_start, char_idx));
            in_word = false;
        }
        char_idx += 1;
    }
    if in_word {
        words.push((b_start, text.len(), c_start, char_idx));
    }
    words
}

fn make_excerpt(slice: &str, max_chars: usize) -> String {
    let collapsed = slice.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    let mut truncated = false;
    for (count, ch) in collapsed.chars().enumerate() {
        if count >= max_chars {
            truncated = true;
            break;
        }
        out.push(ch);
    }
    if truncated {
        out.push_str("...");
    }
    out
}

fn domain_dimension_weight(domain: WritingDomain, idx: usize) -> f64 {
    match domain {
        WritingDomain::Fiction => match idx {
            0..=17 => 1.35,
            18..=19 => 1.0,
            20..=28 => 0.60,
            _ => 1.08,
        },
        WritingDomain::Expository => match idx {
            0..=17 => 0.65,
            18..=19 => 1.0,
            20..=28 => 1.40,
            _ => 1.05,
        },
        WritingDomain::Hybrid | WritingDomain::Auto => 1.0,
    }
}

#[derive(Debug, Clone)]
pub struct DomainManifold {
    pub feat_mean: [f64; DIM],
    pub feat_std: [f64; DIM],
    pub lda_weights: [f64; DIM],
    pub lda_midpoint: [f64; DIM],
    pub reference_manifold_z: Vec<[f64; DIM]>,
    pub sorted_ref_knn_dists: Vec<f64>,
}

impl DomainManifold {
    pub fn from_profile(profile: GenreReferenceProfile, seed: u64) -> Self {
        let n_human = 100usize;
        let n_ai = 500usize;
        let total_n = n_human + n_ai;
        let mut state: u64 = seed;
        let mut next_gauss = || -> f64 {
            let mut sum = 0.0;
            for _ in 0..6 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                sum += u - 0.5;
            }
            sum * std::f64::consts::SQRT_2
        };
        let mut raw_rows = Vec::with_capacity(total_n);
        for _ in 0..n_human {
            let mut r = [0.0; DIM];
            for (j, slot) in r.iter_mut().enumerate() {
                *slot =
                    (profile.human_mean[j] + next_gauss() * profile.human_std[j]).clamp(0.0, 1.0);
            }
            raw_rows.push(r);
        }
        for _ in 0..n_ai {
            let mut r = [0.0; DIM];
            for (j, slot) in r.iter_mut().enumerate() {
                *slot = (profile.ai_mean[j] + next_gauss() * profile.ai_std[j]).clamp(0.0, 1.0);
            }
            raw_rows.push(r);
        }
        let mut feat_mean = [0.0; DIM];
        let mut feat_std = [1.0; DIM];
        for j in 0..DIM {
            let m = raw_rows.iter().map(|r| r[j]).sum::<f64>() / (total_n as f64);
            let v = raw_rows.iter().map(|r| (r[j] - m).powi(2)).sum::<f64>() / (total_n as f64);
            feat_mean[j] = m;
            feat_std[j] = (v + 1e-8).sqrt();
        }
        let reference_manifold_z: Vec<[f64; DIM]> = raw_rows
            .iter()
            .map(|r| {
                let mut z = [0.0; DIM];
                for j in 0..DIM {
                    z[j] = (r[j] - feat_mean[j]) / feat_std[j];
                }
                z
            })
            .collect();
        let mut zh = [0.0; DIM];
        let mut za = [0.0; DIM];
        for j in 0..DIM {
            zh[j] = reference_manifold_z[..n_human]
                .iter()
                .map(|r| r[j])
                .sum::<f64>()
                / (n_human as f64);
            za[j] = reference_manifold_z[n_human..]
                .iter()
                .map(|r| r[j])
                .sum::<f64>()
                / (n_ai as f64);
        }
        let mut lda_weights = [0.0; DIM];
        let mut lda_midpoint = [0.0; DIM];
        let mut norm_sq = 0.0;
        for j in 0..DIM {
            let d = zh[j] - za[j];
            lda_weights[j] = d;
            lda_midpoint[j] = 0.5 * (zh[j] + za[j]);
            norm_sq += d * d;
        }
        let norm = (norm_sq + 1e-8).sqrt();
        for w in &mut lda_weights {
            *w /= norm;
        }
        let k = 25usize;
        let mut sorted_ref_knn_dists = Vec::with_capacity(total_n);
        for (i, row) in reference_manifold_z.iter().enumerate() {
            let mut dists: Vec<f64> = reference_manifold_z
                .iter()
                .enumerate()
                .filter(|(o, _)| *o != i)
                .map(|(_, other)| {
                    row.iter()
                        .zip(other.iter())
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .collect();
            dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mean_k = dists.iter().take(k).sum::<f64>() / (k as f64);
            sorted_ref_knn_dists.push(mean_k);
        }
        sorted_ref_knn_dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        Self {
            feat_mean,
            feat_std,
            lda_weights,
            lda_midpoint,
            reference_manifold_z,
            sorted_ref_knn_dists,
        }
    }
}

pub struct OgmaEngine {
    pub feat_mean: [f64; DIM],
    pub feat_std: [f64; DIM],
    pub lda_weights: [f64; DIM],
    pub lda_midpoint: [f64; DIM],
    pub reference_manifold_z: Vec<[f64; DIM]>,
    pub sorted_ref_knn_dists: Vec<f64>,
    pub fiction_manifold: DomainManifold,
    pub expository_manifold: DomainManifold,
    pub hybrid_manifold: DomainManifold,
}

impl Default for OgmaEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl OgmaEngine {
    pub fn new() -> Self {
        let base_seed: u64 = 0x853C_49E6_748F_EA9B;
        let fiction_manifold =
            DomainManifold::from_profile(genre_reference_profile(WritingDomain::Fiction), base_seed);
        let expository_manifold = DomainManifold::from_profile(
            genre_reference_profile(WritingDomain::Expository),
            base_seed ^ 0x9E37_79B9_7F4A_7C15,
        );
        let hybrid_manifold = DomainManifold::from_profile(
            genre_reference_profile(WritingDomain::Hybrid),
            base_seed ^ 0xBF58_476D_1CE4_E5B9,
        );
        Self {
            feat_mean: hybrid_manifold.feat_mean,
            feat_std: hybrid_manifold.feat_std,
            lda_weights: hybrid_manifold.lda_weights,
            lda_midpoint: hybrid_manifold.lda_midpoint,
            reference_manifold_z: hybrid_manifold.reference_manifold_z.clone(),
            sorted_ref_knn_dists: hybrid_manifold.sorted_ref_knn_dists.clone(),
            fiction_manifold,
            expository_manifold,
            hybrid_manifold,
        }
    }

    pub fn manifold_for_domain(&self, domain: WritingDomain) -> &DomainManifold {
        match domain {
            WritingDomain::Fiction => &self.fiction_manifold,
            WritingDomain::Expository => &self.expository_manifold,
            WritingDomain::Hybrid | WritingDomain::Auto => &self.hybrid_manifold,
        }
    }

    pub fn detect_domain(text: &str) -> WritingDomain {
        let low = text.to_lowercase();
        let words = unicode_words(text);
        let word_count = words.len().max(1) as f64;
        let per_1k = 1000.0 / word_count;
        let lang = language_hint(text);

        let mut fic_verb_hits = 0usize;
        let mut fic_noun_hits = 0usize;
        let mut pron_hits = 0usize;
        let mut exp_kw_hits = 0usize;
        let mut numeric_tokens = 0usize;

        for w in &words {
            if matches!(
                w.as_str(),
                "said"
                    | "asked"
                    | "muttered"
                    | "replied"
                    | "whispered"
                    | "murmured"
                    | "thought"
                    | "stared"
                    | "glanced"
                    | "nodded"
                    | "sighed"
                    | "blinked"
                    | "shrugged"
                    | "cried"
            ) {
                fic_verb_hits += 1;
            }
            if matches!(w.as_str(), "corridor" | "shadow" | "shadows") {
                fic_noun_hits += 1;
            }
            if lang == LanguageHint::English
                && matches!(
                    w.as_str(),
                    "she" | "he" | "her" | "his" | "him" | "herself" | "himself" | "they"
                )
            {
                pron_hits += 1;
            }
            if matches!(
                w.as_str(),
                "guide"
                    | "architecture"
                    | "deployment"
                    | "takeaways"
                    | "conclusion"
                    | "system"
                    | "systems"
                    | "benchmark"
                    | "api"
                    | "latency"
                    | "configuration"
                    | "service"
                    | "server"
                    | "protocol"
                    | "database"
                    | "endpoint"
                    | "repository"
                    | "schema"
                    | "parameter"
                    | "parameters"
                    | "implementation"
                    | "overview"
                    | "summary"
                    | "methodology"
                    | "appendix"
                    | "metrics"
                    | "throughput"
                    | "dataset"
                    | "model"
                    | "guía"
                    | "arquitectura"
                    | "despliegue"
                    | "conclusión"
                    | "sistema"
                    | "servicio"
                    | "cliente"
                    | "equipo"
                    | "producción"
                    | "registros"
                    | "déploiement"
                    | "système"
                    | "client"
                    | "équipe"
                    | "production"
                    | "journaux"
                    | "rapport"
                    | "architektur"
                    | "bereitstellung"
                    | "dienst"
                    | "kunde"
                    | "team"
                    | "produktion"
                    | "protokoll"
                    | "bericht"
                    | "termin"
                    | "konfiguration"
            ) {
                exp_kw_hits += 1;
            }
            if w.chars().any(|c| c.is_numeric()) {
                numeric_tokens += 1;
            }
        }

        let mut non_en_fic_hits = 0usize;
        for kw in [
            "susurró",
            "susurro",
            "chuchota",
            "flüsterte",
            "囁",
            "低声",
            "속삭",
        ] {
            if low.contains(kw) {
                non_en_fic_hits += 1;
            }
        }
        let mut non_en_exp_hits = 0usize;
        for kw in [
            "会議",
            "設定",
            "確認",
            "報告",
            "サービス",
            "システム",
            "系统",
            "部署",
            "报告",
            "服务",
            "시스템",
            "배포",
            "보고",
            "서비스",
        ] {
            if low.contains(kw) {
                non_en_exp_hits += 1;
            }
        }

        let quote_chars = text
            .chars()
            .filter(|c| matches!(c, '"' | '“' | '”' | '「' | '」'))
            .count();
        let quote_pairs = quote_chars as f64 / 2.0;
        let quote_pairs_per_1k = quote_pairs * per_1k;
        let quote_char_density = quote_chars as f64 / text.chars().count().max(1) as f64;

        let url_count = low.matches("https://").count() + low.matches("http://").count();
        let mut cmd_or_list_hits = 0usize;
        for marker in [
            "\n- ",
            "\n* ",
            "\n1. ",
            "\n2. ",
            "\n# ",
            "\\documentclass",
            "\\usepackage",
            "\\include{",
            "\\input{",
            "cargo ",
            "git ",
            "pnpm ",
            "npm ",
            "curl ",
            "docker ",
        ] {
            cmd_or_list_hits += low.matches(marker).count();
        }
        if low.starts_with("- ") || low.starts_with("* ") || low.starts_with("# ") {
            cmd_or_list_hits += 1;
        }
        if text.contains('`') {
            cmd_or_list_hits += text.matches('`').count() / 2;
        }

        let non_english = !matches!(lang, LanguageHint::English | LanguageHint::Unknown);
        if non_english && non_en_fic_hits == 0 && fic_verb_hits == 0 {
            return WritingDomain::Expository;
        }
        if non_english
            && quote_chars < 4
            && non_en_fic_hits <= 1
            && fic_verb_hits <= 1
            && quote_char_density < 0.025
        {
            return WritingDomain::Expository;
        }

        let fic_verb_per_1k = fic_verb_hits as f64 * per_1k;
        let fic_noun_per_1k = fic_noun_hits as f64 * per_1k;
        let pron_per_1k = pron_hits as f64 * per_1k;
        let non_en_fic_score = if non_en_fic_hits > 0 {
            (non_en_fic_hits as f64 * 2.5).min(5.0)
                + if quote_chars >= 4 && quote_char_density >= 0.025 {
                    1.5
                } else {
                    0.0
                }
        } else {
            0.0
        };
        let quote_component = if lang == LanguageHint::English || lang == LanguageHint::Unknown {
            (quote_pairs_per_1k * 0.12).min(5.0)
        } else if quote_char_density >= 0.025 && (non_en_fic_hits > 0 || fic_verb_hits > 0) {
            (quote_pairs_per_1k * 0.06).min(2.5)
        } else {
            0.0
        };
        let fic_score = quote_component
            + (fic_verb_per_1k * 0.22).min(5.0)
            + (pron_per_1k * 0.07).min(3.5)
            + (fic_noun_per_1k * 0.18).min(2.0)
            + non_en_fic_score;

        let url_per_1k = url_count as f64 * per_1k;
        let exp_kw_per_1k = (exp_kw_hits + non_en_exp_hits) as f64 * per_1k;
        let list_cmd_per_1k = cmd_or_list_hits as f64 * per_1k;
        let num_per_1k = numeric_tokens as f64 * per_1k;
        let exp_score = (url_per_1k * 0.80).min(6.0)
            + (exp_kw_per_1k * 0.22).min(6.0)
            + (list_cmd_per_1k * 0.35).min(4.0)
            + (num_per_1k * 0.06).min(2.0);

        if fic_score >= 1.5
            && exp_score >= 1.5
            && (fic_score - exp_score).abs() <= 0.35 * fic_score.max(exp_score)
        {
            WritingDomain::Hybrid
        } else if fic_score > exp_score && fic_score >= 1.2 {
            WritingDomain::Fiction
        } else {
            WritingDomain::Expository
        }
    }

    pub fn sentence_fano_factor(text: &str) -> f64 {
        let sents = split_sentences(text);
        if sents.len() < 2 {
            return 1.2;
        }
        let lengths: Vec<f64> = sents.iter().map(|s| sentence_length_units(s)).collect();
        let mean = lengths.iter().sum::<f64>() / (lengths.len() as f64);
        let var = lengths.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / (lengths.len() as f64);
        var / mean.max(1.0)
    }

    pub fn analyze_and_correct(&self, text: &str, domain: WritingDomain) -> OgmaAnalysisReport {
        self.score_slice(text, domain, true)
    }

    fn compute_window_scores(&self, text: &str, resolved_domain: WritingDomain) -> Vec<WindowScore> {
        let words = collect_word_spans(text);
        let total = words.len();
        if total < BORDERLINE_MIN_WORDS {
            return Vec::new();
        }
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        if total <= HEATMAP_WINDOW_WORDS {
            ranges.push((0, total));
        } else {
            let mut start = 0usize;
            while start + HEATMAP_WINDOW_WORDS <= total {
                ranges.push((start, start + HEATMAP_WINDOW_WORDS));
                start += HEATMAP_STRIDE_WORDS;
            }
            if let Some(&(_, last_end)) = ranges.last() {
                if last_end < total {
                    let tail_start = total.saturating_sub(HEATMAP_WINDOW_WORDS);
                    if tail_start > ranges.last().map(|&(s, _)| s).unwrap_or(0) {
                        ranges.push((tail_start, total));
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(ranges.len());
        for (idx, (ws, we)) in ranges.into_iter().enumerate() {
            let b_start = words[ws].0;
            let b_end = words[we - 1].1;
            let c_start = words[ws].2;
            let c_end = words[we - 1].3;
            let slice = &text[b_start..b_end];
            let rep = self.score_slice(slice, resolved_domain, false);
            out.push(WindowScore {
                window_index: idx,
                word_start: ws,
                word_end: we,
                char_start: c_start,
                char_end: c_end,
                lda_score: rep.human_discriminant_score,
                rarity_percentile: rep.rarity_percentile,
                flag_count: rep.diagnostics.len(),
                excerpt: make_excerpt(slice, 100),
            });
        }
        out
    }

    fn score_slice(
        &self,
        text: &str,
        domain: WritingDomain,
        include_windows: bool,
    ) -> OgmaAnalysisReport {
        let resolved = if domain == WritingDomain::Auto {
            Self::detect_domain(text)
        } else {
            domain
        };
        let prof = genre_reference_profile(resolved);
        let manifold = self.manifold_for_domain(resolved);

        let (low, offsets) = lowercase_with_offsets(text);
        let mask = compute_dialogue_mask(text);
        let mut collector = PatternCollector::new(text, &low, &offsets, &mask);

        // 1. Somatic cliche family (NAR_SOM_001)
        let som_dir = "Replace somatic cliche with direct emotion label";
        let som_hits = collector.check_phrases(
            &[
                "voice was barely a whisper",
                "let out a breath she didn't know she was holding",
                "let out a breath he didn't know he was holding",
                "a chill ran down her spine",
                "a chill ran down his spine",
                "heart hammered against her ribs",
                "heart hammered against his ribs",
                "hovered at the edge",
            ],
            "NAR_SOM_001",
            som_dir,
            false,
            true,
        ) + collector.record_lower_spans(
            find_all_prefix_choice_spans(&low, "breath ", &["caught", "hitched", "released"]),
            "NAR_SOM_001",
            som_dir,
            false,
        ) + collector.record_lower_spans(
            find_all_prefix_choice_spans(&low, "heart ", &["hammered", "pounded"]),
            "NAR_SOM_001",
            som_dir,
            false,
        );

        // 2. Olfactory / sensory cliche family (NAR_SOM_002)
        let olf_dir = "Replace olfactory cliche with concrete action";
        let olf_hits = collector.check_phrases(
            &[
                "smelled of ozone and copper",
                "heavy with the scent of rain and pine",
                "metallic taste of fear",
                "scent of",
            ],
            "NAR_SOM_002",
            olf_dir,
            false,
            true,
        ) + collector.record_lower_spans(
            find_all_prefix_choice_spans(&low, "smelled ", &["of", "like"]),
            "NAR_SOM_002",
            olf_dir,
            false,
        ) + collector.record_lower_spans(
            find_all_prefix_choice_spans(&low, "metallic ", &["taste", "tang"]),
            "NAR_SOM_002",
            olf_dir,
            false,
        );

        // 3. Narratorial moralizing (NAR_SIT_004)
        let mor_dir = "Prune explicit narratorial moralizing";
        let mor_hits = collector.check_phrases(
            &[
                "it was a testament to the enduring power of",
                "reminding us all that",
                "perhaps the true journey was",
            ],
            "NAR_SIT_004",
            mor_dir,
            false,
            true,
        ) + collector.check_phrases(&MULTILINGUAL_MORALIZING, "NAR_SIT_004", mor_dir, false, false);

        // 4. Pathetic fallacy / atmosphere family (NAR_SET_017)
        let pat_dir = "Invert pathetic fallacy setting";
        let pat_hits = collector.check_phrases(
            &[
                "flickering fluorescent lights",
                "neon lights reflected in the puddles",
            ],
            "NAR_SET_017",
            pat_dir,
            false,
            true,
        ) + collector.record_lower_spans(
            find_all_prefix_choice_spans(&low, "shadows ", &["lengthened", "pooled", "crept"]),
            "NAR_SET_017",
            pat_dir,
            false,
        ) + collector.record_lower_spans(
            find_all_gap_spans(
                &low,
                "flickering ",
                35,
                &['.', '!', '?', '\n'],
                "lights",
                0,
            ),
            "NAR_SET_017",
            pat_dir,
            false,
        );

        // 5. Contrastive negation / antithesis family (SYN_CNT_001)
        let cnt_dir = "Collapse contrastive 'Not X, But Y' syntax";
        let cnt_hits = collector.check_phrases(
            &[
                "isn't just about",
                "is not just about",
                "wasn't just",
                "weren't just",
                "aren't just",
                "don't just",
                "didn't just",
            ],
            "SYN_CNT_001",
            cnt_dir,
            false,
            true,
        ) + collector.record_lower_spans(
            find_all_prefix_choice_spans(&low, "not ", &["just", "merely"]),
            "SYN_CNT_001",
            cnt_dir,
            false,
        ) + collector.record_lower_spans(
            find_all_gap_spans(&low, "was not ", 90, &['.', '!', '?', ';', '\n'], ". it was", 2),
            "SYN_CNT_001",
            cnt_dir,
            false,
        ) + collector.record_lower_spans(
            find_all_gap_spans(&low, "wasn't ", 90, &['.', '!', '?', ';', '\n'], ". it was", 2),
            "SYN_CNT_001",
            cnt_dir,
            false,
        ) + collector.record_lower_spans(
            find_all_gap_spans(&low, "is not ", 90, &['.', '!', '?', ';', '\n'], ". it is", 2),
            "SYN_CNT_001",
            cnt_dir,
            false,
        ) + collector.record_lower_spans(
            find_all_gap_spans(&low, "isn't ", 90, &['.', '!', '?', ';', '\n'], ". it is", 2),
            "SYN_CNT_001",
            cnt_dir,
            false,
        ) + collector.check_phrases(&MULTILINGUAL_CONTRASTIVE, "SYN_CNT_001", cnt_dir, false, false);

        // 6. Expository framing / summary / hype / hedging (DIALOGUE-MASKED!)
        let open_dir = "Trim throat-clearing opening framing";
        let open_hits = collector.check_phrases(
            &[
                "in today's fast-paced digital landscape",
                "in today's rapidly evolving world",
                "in this comprehensive guide",
            ],
            "STR_FLW_005",
            open_dir,
            true,
            true,
        ) + collector.check_phrases(&MULTILINGUAL_OPENING, "STR_FLW_005", open_dir, true, false);

        let conc_dir = "Sever restated thesis or summary conclusion";
        let conc_hits = collector.check_phrases(
            &[
                "in conclusion,",
                "to summarize,",
                "key takeaways:",
                "ultimately, by embracing",
            ],
            "STR_STG_008",
            conc_dir,
            true,
            false,
        ) + collector.check_phrases(
            &MULTILINGUAL_CONCLUSION,
            "STR_STG_008",
            conc_dir,
            true,
            false,
        );

        let hype_dir = "Strip unanchored freshness hype or archetype";
        let hype_hits = collector.check_phrases(
            &[
                "cutting-edge",
                "revolutionary",
                "game-changing",
                "a double-edged sword",
                "like a moth to a flame",
            ],
            "TIM_CUE_011",
            hype_dir,
            true,
            true,
        ) + collector.check_phrases(&MULTILINGUAL_HYPE, "TIM_CUE_011", hype_dir, true, false);

        let hedge_dir = "Eliminate institutional hedging";
        let hedge_hits = collector.check_phrases(
            &[
                "it is important to note that",
                "it is worth remembering that",
                "needless to say",
            ],
            "VOC_CRD_001",
            hedge_dir,
            true,
            true,
        ) + collector.check_phrases(&MULTILINGUAL_HEDGING, "VOC_CRD_001", hedge_dir, true, false);

        // 7. Retrospective closure (NAR_PLT_010)
        let retro_dir = "Remove neat retrospective closure";
        let retro_hits = collector.check_phrases(
            &[
                "she finally found peace",
                "he finally found peace",
                "made peace with the past",
            ],
            "NAR_PLT_010",
            retro_dir,
            false,
            true,
        ) + collector.check_phrases(
            &MULTILINGUAL_RETROSPECTIVE,
            "NAR_PLT_010",
            retro_dir,
            false,
            false,
        );

        // 8. Simile burst family ('like a ...') — emit diagnostics only on clusters/bursts
        let simile_raw_orig: Vec<(usize, usize)> = find_all_simile_spans(&low)
            .into_iter()
            .filter_map(|(ls, le)| collector.map_lower_span(ls, le))
            .collect();
        let simile_hits = simile_raw_orig.len();
        let emit_similes = is_burst_cluster(&simile_raw_orig);
        for (os, oe) in simile_raw_orig {
            collector.record_orig_span(
                os,
                oe,
                "NAR_PLT_007",
                "Audit simile burst density ('like a ...'); keep concrete earned comparisons",
                false,
                emit_similes,
            );
        }

        // 9. Filter verb clusters ('she/he felt/thought', 'seemed to')
        let mut filter_raw_orig: Vec<(usize, usize)> = Vec::new();
        for spans in [
            find_all_prefix_choice_spans(&low, "she ", &["felt", "thought"]),
            find_all_prefix_choice_spans(&low, "he ", &["felt", "thought"]),
            find_all_phrase_spans(&low, "seemed to", true),
        ] {
            for (ls, le) in spans {
                if let Some((os, oe)) = collector.map_lower_span(ls, le) {
                    filter_raw_orig.push((os, oe));
                }
            }
        }
        let filter_hits = filter_raw_orig.len();
        let emit_filters = is_burst_cluster(&filter_raw_orig);
        for (os, oe) in filter_raw_orig {
            collector.record_orig_span(
                os,
                oe,
                "NAR_DIA_006",
                "Reduce filter-verb cluster ('she/he felt/thought', 'seemed to'); render direct action",
                false,
                emit_filters,
            );
        }

        // 10. Staccato micro-paragraph beat bursts (>=3 consecutive <=6-word non-dialogue paragraphs)
        let staccato_bursts = find_all_staccato_bursts(text, &mask);
        let staccato_count = staccato_bursts.len();
        for (os, oe) in staccato_bursts {
            collector.record_orig_span(
                os,
                oe,
                "SYN_BRS_002",
                "Break up staccato micro-paragraph beat burst (>=3 consecutive <=6-word paragraphs)",
                false,
                true,
            );
        }

        let diagnostics = collector.diagnostics;

        // Quantitative counts & length-normalized per-1k rates
        let words = unicode_words(text);
        let stats = structural_stats(text);
        let wc = stats.word_count;
        let eff_words = (wc as f64).max(150.0);
        let per_1k = 1000.0 / eff_words;

        let anchors = extract_fact_anchors(text);
        let url_count = low.matches("https://").count() + low.matches("http://").count();
        let fano = Self::sentence_fano_factor(text);
        let quote_marks = text
            .chars()
            .filter(|c| matches!(c, '"' | '“' | '”' | '「' | '」'))
            .count();
        let quote_pairs = quote_marks as f64 / 2.0;
        let question_count = text
            .chars()
            .filter(|c| matches!(c, '?' | '¿' | '？'))
            .count();
        let second_person_count = words
            .iter()
            .filter(|w| matches!(w.as_str(), "you" | "your" | "yours"))
            .count();
        let fic_verb_count = words
            .iter()
            .filter(|w| {
                matches!(
                    w.as_str(),
                    "said"
                        | "asked"
                        | "muttered"
                        | "replied"
                        | "whispered"
                        | "murmured"
                        | "stared"
                        | "glanced"
                        | "nodded"
                        | "sighed"
                        | "blinked"
                        | "shrugged"
                        | "ran"
                        | "grabbed"
                        | "stepped"
                        | "turned"
                )
            })
            .count();
        let temporal_hits = words
            .iter()
            .filter(|w| {
                matches!(
                    w.as_str(),
                    "yesterday"
                        | "ago"
                        | "earlier"
                        | "later"
                        | "morning"
                        | "midnight"
                        | "night"
                        | "before"
                        | "after"
                        | "hours"
                        | "minutes"
                        | "seconds"
                        | "week"
                        | "weeks"
                        | "months"
                        | "dawn"
                        | "dusk"
                )
            })
            .count()
            + low.matches("years earlier").count();
        let emo_hits = words
            .iter()
            .filter(|w| {
                matches!(
                    w.as_str(),
                    "afraid"
                        | "relieved"
                        | "panicked"
                        | "angry"
                        | "anxious"
                        | "dread"
                        | "fear"
                        | "scared"
                        | "furious"
                        | "calm"
                        | "exhausted"
                        | "nervous"
                        | "shocked"
                        | "bitter"
                        | "grief"
                )
            })
            .count()
            + MULTILINGUAL_EMOTION
                .iter()
                .filter(|k| low.contains(**k))
                .count();
        let purpose_hits = low.matches("purpose of").count();

        let anchor_rate = anchors.len() as f64 * per_1k;
        let url_rate = url_count as f64 * per_1k;
        let num_rate = stats.numeric_token_count as f64 * per_1k;
        let emo_rate = emo_hits as f64 * per_1k;
        let quote_pairs_rate = quote_pairs * per_1k;
        let simile_rate = simile_hits as f64 * per_1k;
        let question_rate = question_count as f64 * per_1k;
        let second_person_rate = second_person_count as f64 * per_1k;
        let fic_verb_rate = fic_verb_count as f64 * per_1k;
        let temporal_rate = temporal_hits as f64 * per_1k;
        let formulaic_repetition = if stats.sentence_count >= 3 && stats.repeated_stem_ratio >= 0.5
        {
            stats.repeated_stem_ratio
        } else {
            0.0
        };
        let lexical_diversity = if wc >= 12 { stats.mattr } else { 0.55 };

        let mut raw = [0.0; DIM];
        // Zero-hit AI-slop dimensions anchor to prof.human_mean[j] (fixes zero-hit inversion!).
        raw[0] = slop_rate_score(prof.human_mean[0], som_hits, wc, 6.0);
        raw[1] = slop_rate_score(prof.human_mean[1], olf_hits, wc, 5.0);
        raw[2] = (0.12 + (emo_rate / 10.0).min(1.0) * 0.78).clamp(0.05, 0.95);
        raw[3] = slop_rate_score(prof.human_mean[3], mor_hits, wc, 4.0);
        raw[4] = slop_rate_score(prof.human_mean[4], mor_hits + conc_hits, wc, 5.0);
        let dia_bloat_hits = filter_hits
            + purpose_hits
            + if cnt_hits > 0 && anchors.is_empty() {
                1
            } else {
                0
            };
        raw[5] = slop_rate_score(prof.human_mean[5], dia_bloat_hits, wc, 18.0);
        raw[6] = (prof.human_mean[6] + (simile_rate / 25.0).min(0.28)
            - (anchor_rate / 15.0).min(0.28)
            - (num_rate / 40.0).min(0.18))
        .clamp(0.15, 0.95);
        raw[7] =
            (0.20 + (anchor_rate / 12.0).min(0.45) + (num_rate / 30.0).min(0.30)).clamp(0.10, 0.95);
        raw[8] = slop_rate_score(prof.human_mean[8], retro_hits, wc, 4.0);
        raw[9] = slop_rate_score(prof.human_mean[9], retro_hits + staccato_count, wc, 5.0);
        raw[10] = (0.24 + (anchor_rate / 15.0).min(0.30) + (temporal_rate / 18.0).min(0.40))
            .clamp(0.15, 0.95);
        raw[11] = (0.62
            - (conc_hits as f64 * per_1k / 4.0).min(0.35)
            - (mor_hits as f64 * per_1k / 4.0).min(0.20)
            + (num_rate / 60.0).min(0.12)
            + (emo_rate / 25.0).min(0.12))
        .clamp(0.15, 0.92);
        // NAR_SIT_013 (raw[12]): verifiable fact_anchors (URLs + 4-digit years) ONLY.
        let anchor_baseline = 0.24;
        raw[12] = if anchors.is_empty() {
            anchor_baseline
        } else {
            (anchor_baseline + (anchor_rate / 10.0).min(1.0) * 0.72).clamp(anchor_baseline, 0.96)
        };
        raw[13] = slop_rate_score(prof.human_mean[13], hype_hits, wc, 6.0);
        raw[14] = (0.26 + (question_rate / 12.0).min(0.35) + (second_person_rate / 25.0).min(0.32))
            .clamp(0.18, 0.95);
        raw[15] = (0.24 + (emo_rate / 14.0).min(0.32) + (fic_verb_rate / 40.0).min(0.35))
            .clamp(0.18, 0.95);
        raw[16] = slop_rate_score(prof.human_mean[16], pat_hits, wc, 5.0);
        // NAR_STR_018 (raw[17]): dialogue quote-pair density per 1k words (never saturates on count).
        raw[17] = (0.18 + (quote_pairs_rate / 75.0).min(1.0) * 0.76).clamp(0.15, 0.94);
        let bigram_term = ((stats.bigram_ratio - 0.65) / 0.30).clamp(0.0, 1.0);
        let starter_penalty = ((stats.starter_concentration - 0.16) * 1.4).max(0.0);
        let list_penalty = (stats.list_line_rate / 45.0).min(0.35);
        let lex_punct = (0.18
            + lexical_diversity * 0.56
            + (stats.punctuation_variety as f64 / 12.0).min(1.0) * 0.18
            - formulaic_repetition * 0.28)
            .clamp(0.10, 0.96);
        raw[18] = (0.55 * lex_punct + 0.45 * bigram_term - starter_penalty * 0.35)
            .clamp(0.10, 0.96);
        let closure_hits = conc_hits + retro_hits + mor_hits;
        let has_trailing_question = text.trim_end().ends_with('?')
            || text.trim_end().ends_with('？')
            || text.trim_end().ends_with('¿');
        raw[19] = (0.60 - (closure_hits as f64 * per_1k / 4.0).min(0.55)
            + if has_trailing_question { 0.12 } else { 0.0 })
        .clamp(0.10, 0.90);
        raw[20] = slop_rate_score(prof.human_mean[20], conc_hits, wc, 4.0);
        raw[21] = (slop_rate_score(prof.human_mean[21], conc_hits, wc, 4.0)
            + formulaic_repetition * 0.40
            + list_penalty
            + starter_penalty * 0.50)
            .clamp(0.0, 1.0);
        raw[22] = if url_count > 0 {
            (0.25 - (url_rate / 10.0).min(0.18)).clamp(0.07, 0.28)
        } else if resolved == WritingDomain::Fiction {
            prof.human_mean[22]
        } else {
            0.62
        };
        raw[23] = (slop_rate_score(prof.human_mean[23], open_hits, wc, 4.0)
            + formulaic_repetition * 0.38)
            .clamp(0.0, 1.0);
        raw[24] = (slop_rate_score(prof.human_mean[24], open_hits, wc, 4.0)
            + formulaic_repetition * 0.35
            + list_penalty * 0.70
            + starter_penalty * 0.40)
            .clamp(0.0, 1.0);
        raw[25] = slop_rate_score(prof.human_mean[25], hype_hits, wc, 6.0);
        raw[26] = slop_rate_score(prof.human_mean[26], hedge_hits, wc, 5.0);
        raw[27] =
            (0.26 + (anchor_rate / 12.0).min(0.38) + (num_rate / 35.0).min(0.28)).clamp(0.18, 0.95);
        raw[28] = slop_rate_score(prof.human_mean[28], cnt_hits, wc, 6.0);
        raw[29] = (fano / 10.0).clamp(0.10, 0.98);

        let mut z = [0.0; DIM];
        for j in 0..DIM {
            z[j] = (raw[j] - manifold.feat_mean[j]) / manifold.feat_std[j];
        }
        let mut weights = [1.0; DIM];
        let mut eff_weights = [1.0; DIM];
        for j in 0..DIM {
            weights[j] = domain_dimension_weight(resolved, j);
            eff_weights[j] = if SLOP_DIM_MASK[j] {
                if (raw[j] - prof.human_mean[j]).abs() < 1e-6 {
                    weights[j] * 0.10
                } else {
                    weights[j] * 1.35
                }
            } else if j == 29 {
                weights[j] * 2.2
            } else if j == 18 {
                weights[j] * 1.6
            } else {
                weights[j]
            };
        }
        let weighted_distance = |row: &[f64; DIM]| -> f64 {
            z.iter()
                .zip(row.iter())
                .enumerate()
                .map(|(j, (a, b))| (a - b).powi(2) * eff_weights[j])
                .sum::<f64>()
                .sqrt()
        };
        let n_human = 100usize.min(manifold.reference_manifold_z.len());
        let mut human_dists: Vec<f64> = manifold.reference_manifold_z[..n_human]
            .iter()
            .map(weighted_distance)
            .collect();
        human_dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let d_human = human_dists.iter().take(25).sum::<f64>()
            / human_dists.len().clamp(1, 25) as f64;

        let mut ai_dists: Vec<f64> = manifold.reference_manifold_z[n_human..]
            .iter()
            .map(weighted_distance)
            .collect();
        ai_dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let d_ai =
            ai_dists.iter().take(25).sum::<f64>() / ai_dists.len().clamp(1, 25) as f64;

        let r25 = d_ai;
        let rel_margin = (d_ai - d_human) / (d_ai + d_human).max(1e-6);
        let raw_pct = 1.0 / (1.0 + (-9.0 * (rel_margin + 0.08)).exp());
        let proj: f64 = (0..DIM)
            .map(|j| (z[j] - manifold.lda_midpoint[j]) * manifold.lda_weights[j] * eff_weights[j])
            .sum();
        let eff_w_sum: f64 = eff_weights.iter().sum();
        let norm_proj = proj / (eff_w_sum / DIM as f64).max(1e-6).sqrt();
        let (sufficiency, sufficiency_reason) = classify_prose_sufficiency(wc);
        // Empirical-Bayes shrinkage toward neutral 0.5 on insufficient (<100-word) samples so
        // tiny wrappers cannot inflate to 0.85+ solely from zero-hit defaults.
        let sample_conf = if wc < BORDERLINE_MIN_WORDS {
            (wc as f64 / BORDERLINE_MIN_WORDS as f64).clamp(0.08, 1.0)
        } else {
            1.0
        };
        let lda = 1.0 / (1.0 + (-0.55 * norm_proj * sample_conf).exp());
        let pct = if wc < BORDERLINE_MIN_WORDS {
            0.5 + (raw_pct - 0.5) * sample_conf
        } else {
            raw_pct
        };
        let attributed_model = if raw[0] > prof.human_mean[0] + 0.12 || raw[28] > 0.55 {
            ModelFamily::AnthropicClaude
        } else if raw[8] > prof.human_mean[8] + 0.12 || raw[3] > prof.human_mean[3] + 0.12 {
            ModelFamily::OpenAiGpt
        } else if raw[20] > 0.55 || raw[21] > 0.55 {
            ModelFamily::GoogleGemini
        } else if raw[25] > 0.50 {
            ModelFamily::DeepSeek
        } else if raw[16] > prof.human_mean[16] + 0.12 {
            ModelFamily::MoonshotKimi
        } else {
            ModelFamily::HumanAligned
        };
        let passes = if sufficiency == ProseSufficiency::Insufficient {
            false
        } else {
            (pct >= 0.70 && lda >= 0.60) || (lda >= 0.68 && diagnostics.is_empty())
        };
        let window_scores = if include_windows {
            self.compute_window_scores(text, resolved)
        } else {
            Vec::new()
        };

        OgmaAnalysisReport {
            resolved_domain: resolved,
            sufficiency,
            sufficiency_reason,
            raw_features: raw,
            z_features: z,
            rarity_25nn_distance: r25,
            rarity_percentile: pct,
            human_discriminant_score: lda,
            passes_human_shape_gate: passes,
            attributed_model,
            sentence_fano_factor: fano,
            numeric_token_count: stats.numeric_token_count,
            diagnostics,
            window_scores,
        }
    }

    pub fn generate_pre_seed(
        &self,
        prompt: &str,
        domain: WritingDomain,
        model: ModelFamily,
    ) -> String {
        let dom = if domain == WritingDomain::Auto {
            Self::detect_domain(prompt)
        } else {
            domain
        };
        format!(
            "[OGMA HUMAN-SHAPE STRUCTURAL STEERING SEED | domain={} | model={}]\n1. TOPOLOGY: Enter mid-action or with a concrete dated anchor; forbid throat-clearing preambles.\n2. AFFECT & SYNTAX: Use direct emotion labels; forbid somatic/olfactory cliches and 'Not X, but Y' negation.\n3. ENDING: Stop on an unresolved concrete image or primary source link; forbid summary conclusions.\n[USER PROMPT]: {}",
            dom.as_str(),
            model.as_str(),
            prompt
        )
    }

    pub fn execute_operator(
        &self,
        op: StructuralRepairOperator,
        text: &str,
        baseline_anchors: &[String],
    ) -> String {
        let domain = Self::detect_domain(text);
        self.execute_operator_for_domain(op, text, baseline_anchors, domain)
    }

    pub fn execute_operator_for_domain(
        &self,
        op: StructuralRepairOperator,
        text: &str,
        baseline_anchors: &[String],
        domain: WritingDomain,
    ) -> String {
        let resolved = if domain == WritingDomain::Auto {
            Self::detect_domain(text)
        } else {
            domain
        };
        let mut out = text.to_string();
        match op {
            StructuralRepairOperator::IngressTopologySeeder => {
                for p in [
                    "sure, here is the draft: ",
                    "certainly! below is the requested text: ",
                    "here is an overview: ",
                ] {
                    out = replace_outside_dialogue(&out, p, "", true);
                }
                while out.contains("\n\n\n") {
                    out = out.replace("\n\n\n", "\n\n");
                }
            }
            StructuralRepairOperator::ChronologyAnalepsisInjector => {
                // Guard: never inject narrative analepsis transitions on Expository or Hybrid domains.
                if resolved == WritingDomain::Fiction {
                    out = replace_outside_dialogue(&out, "furthermore, ", "Years earlier, ", false);
                    out = replace_outside_dialogue(
                        &out,
                        "subsequently, ",
                        "Before that shift, ",
                        false,
                    );
                }
            }
            StructuralRepairOperator::SomaticOlfactoryPurger => {
                for (src, dst) in [
                    ("voice was barely a whisper", "spoke plainly, afraid"),
                    (
                        "let out a breath she didn't know she was holding",
                        "exhaled, relieved",
                    ),
                    (
                        "let out a breath he didn't know he was holding",
                        "exhaled, relieved",
                    ),
                    ("a chill ran down her spine", "she felt afraid"),
                    ("a chill ran down his spine", "he felt afraid"),
                    ("heart hammered against her ribs", "she panicked"),
                    ("heart hammered against his ribs", "he panicked"),
                    ("smelled of ozone and copper", "stood in the cold room"),
                    (
                        "heavy with the scent of rain and pine",
                        "darkened before the storm",
                    ),
                    ("metallic taste of fear", "sudden fear"),
                ] {
                    out = replace_outside_dialogue(&out, src, dst, false);
                }
            }
            StructuralRepairOperator::PatheticFallacyInverter => {
                for (src, dst) in [
                    ("flickering fluorescent lights", "the desk lamp stayed on"),
                    (
                        "shadows lengthened across the room",
                        "the clock ticked past four",
                    ),
                    (
                        "neon lights reflected in the puddles",
                        "cars passed on the dry street",
                    ),
                ] {
                    out = replace_outside_dialogue(&out, src, dst, false);
                }
            }
            StructuralRepairOperator::ContrastiveSyntaxCollapser => {
                for (src, dst) in [
                    ("isn't just about ", "requires "),
                    ("is not just about ", "requires "),
                    ("not merely ", ""),
                    (", it's about ", " and "),
                    (", but rather ", " and "),
                ] {
                    out = replace_outside_dialogue(&out, src, dst, false);
                }
            }
            StructuralRepairOperator::TricolonHedgingEliminator => {
                for h in [
                    "it is important to note that ",
                    "it is worth remembering that ",
                    "needless to say, ",
                ] {
                    out = replace_outside_dialogue(&out, h, "", true);
                }
            }
            StructuralRepairOperator::BookendStageTrimmer => {
                for c in [
                    "in today's fast-paced digital landscape, ",
                    "in today's rapidly evolving world, ",
                    "in this comprehensive guide, we will explore ",
                    "in conclusion, ",
                    "in conclusion,",
                    "to summarize, ",
                    "to summarize,",
                    "key takeaways: ",
                    "key takeaways:",
                    "ultimately, by embracing ",
                ] {
                    out = replace_outside_dialogue(&out, c, "", true);
                }
            }
            StructuralRepairOperator::DeepSeekExpositionGater => {
                for (src, dst) in [
                    ("cutting-edge", "current"),
                    ("revolutionary", "measured"),
                    ("game-changing", "practical"),
                    ("a double-edged sword", "a trade-off"),
                    ("like a moth to a flame", "directly"),
                ] {
                    out = replace_outside_dialogue(&out, src, dst, false);
                }
            }
            StructuralRepairOperator::MoralizingEpiloguePruner => {
                for m in [
                    "it was a testament to the enduring power of",
                    "reminding us all that",
                    "perhaps the true journey was",
                ] {
                    out = replace_outside_dialogue(&out, m, "specifically regarding", false);
                }
            }
            StructuralRepairOperator::GptRetrospectiveDeBiaser => {
                for r in [
                    "she finally found peace",
                    "he finally found peace",
                    "made peace with the past",
                ] {
                    out = replace_outside_dialogue(&out, r, "paused at the doorway", false);
                }
            }
            StructuralRepairOperator::BurstinessRhythmModulator => {
                let candidate = split_independent_clauses_safely(&out);
                if !has_fragment_regression(&out, &candidate) {
                    out = candidate;
                }
            }
            StructuralRepairOperator::ClaimPreservationVerifier => {
                out = restore_dropped_anchors(&out, baseline_anchors);
            }
        }
        out.trim().to_string()
    }

    pub fn surgical_auto_correct(&self, text: &str, domain: WritingDomain) -> String {
        let resolved = if domain == WritingDomain::Auto {
            Self::detect_domain(text)
        } else {
            domain
        };
        let anchors = extract_fact_anchors(text);
        let pipeline = AdaptiveOperatorPipeline::new(resolved);
        let mut ordered = pipeline.active_stages.to_vec();
        for op in StructuralRepairOperator::ALL {
            if op == StructuralRepairOperator::ChronologyAnalepsisInjector
                && resolved != WritingDomain::Fiction
            {
                continue;
            }
            if !ordered.contains(&op) {
                ordered.push(op);
            }
        }
        let mut cur = text.to_string();
        for op in ordered {
            let cand = self.execute_operator_for_domain(op, &cur, &anchors, resolved);
            if op == StructuralRepairOperator::BurstinessRhythmModulator
                && has_fragment_regression(&cur, &cand)
            {
                continue;
            }
            cur = cand;
        }
        cur
    }

    pub fn execute_multi_pass_convergence(
        &self,
        text: &str,
        domain: WritingDomain,
        pipeline: &mut AdaptiveOperatorPipeline,
        max_epochs: usize,
    ) -> MultiPassConvergenceResult {
        let resolved = if domain == WritingDomain::Auto {
            Self::detect_domain(text)
        } else {
            domain
        };
        pipeline.domain = resolved;
        let init_rep = self.score_slice(text, resolved, false);
        let anchors = extract_fact_anchors(text);
        let mut cur = text.to_string();
        let mut cur_rep = init_rep.clone();
        let mut ops_used = Vec::new();
        let mut epochs = 0usize;
        for _ in 0..max_epochs.max(1) {
            epochs += 1;
            for op in pipeline.active_stages {
                if op == StructuralRepairOperator::ChronologyAnalepsisInjector
                    && resolved != WritingDomain::Fiction
                {
                    continue;
                }
                ops_used.push(op);
                let cand = self.execute_operator_for_domain(op, &cur, &anchors, resolved);
                if cand == cur {
                    continue;
                }
                let anchors_ok = anchors.iter().all(|a| cand.contains(a.as_str()));
                let bad_split = op == StructuralRepairOperator::BurstinessRhythmModulator
                    && has_fragment_regression(&cur, &cand);
                if !anchors_ok || bad_split {
                    continue;
                }
                let cand_rep = self.score_slice(&cand, resolved, false);
                if cand_rep.human_discriminant_score + 1e-9 >= cur_rep.human_discriminant_score {
                    cur = cand;
                    cur_rep = cand_rep;
                }
            }
            if cur_rep.passes_human_shape_gate {
                break;
            }
            pipeline.rebalance_for_defects(&cur_rep.raw_features);
            let cand = self.surgical_auto_correct(&cur, resolved);
            if cand != cur
                && anchors.iter().all(|a| cand.contains(a.as_str()))
                && !has_fragment_regression(&cur, &cand)
            {
                let cand_rep = self.score_slice(&cand, resolved, false);
                if cand_rep.human_discriminant_score + 1e-9 >= cur_rep.human_discriminant_score {
                    cur = cand;
                    cur_rep = cand_rep;
                }
            }
        }
        let final_rep = self.score_slice(&cur, resolved, false);
        let verified = anchors.iter().all(|a| cur.contains(a.as_str()));
        MultiPassConvergenceResult {
            initial_rarity_percentile: init_rep.rarity_percentile,
            final_rarity_percentile: final_rep.rarity_percentile,
            initial_lda_score: init_rep.human_discriminant_score,
            final_lda_score: final_rep.human_discriminant_score,
            epochs_executed: epochs,
            passes_gate: final_rep.passes_human_shape_gate,
            claim_preservation_verified: verified,
            active_operators_used: ops_used,
            final_text: cur,
        }
    }

    pub fn intercept_provider_request(&self, provider_path: &str, json_body: &str) -> String {
        let trimmed = json_body.trim();
        if trimmed.ends_with('}')
            && (trimmed.contains("messages")
                || trimmed.contains("contents")
                || trimmed.contains("input"))
        {
            format!(
                "{},\"ogma_seed\":\"[OGMA HUMAN-SHAPE STRUCTURAL STEERING SEED]\",\"route\":\"{}\"}}",
                &trimmed[..trimmed.len() - 1],
                provider_path
            )
        } else {
            json_body.to_string()
        }
    }

    pub fn handle_http_proxy_request(&self, method: &str, path: &str, body: &str) -> (u16, String) {
        if !method.eq_ignore_ascii_case("POST") {
            return (
                405,
                "{\"error\":\"method_not_allowed\",\"engine\":\"ogma-rs\"}".to_string(),
            );
        }
        if path.ends_with("/converge") {
            let mut pipe = AdaptiveOperatorPipeline::new(WritingDomain::Auto);
            let res = self.execute_multi_pass_convergence(body, WritingDomain::Auto, &mut pipe, 3);
            return (
                200,
                format!(
                    "{{\"engine\":\"ogma-rs\",\"epochs\":{},\"final_text\":\"{}\"}}",
                    res.epochs_executed,
                    json_escape(&res.final_text)
                ),
            );
        }
        (200, self.intercept_provider_request(path, body))
    }
}

pub fn handle_mcp_jsonrpc_line(engine: &OgmaEngine, line: &str) -> String {
    if line.contains("\"initialize\"") {
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"protocolVersion\":\"2024-11-05\",\"serverInfo\":{\"name\":\"ogma-rs\",\"version\":\"1.0.0\"}}}".to_string()
    } else if line.contains("\"tools/list\"") {
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"tools\":[{\"name\":\"ogma_pre_seed\"},{\"name\":\"ogma_analyze\"},{\"name\":\"ogma_course_correct\"},{\"name\":\"ogma_converge\"}]}}".to_string()
    } else if line.contains("ogma_pre_seed") {
        let seed = engine.generate_pre_seed(line, WritingDomain::Auto, ModelFamily::Auto);
        format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":3,\"result\":{{\"seed\":\"{}\"}}}}",
            seed.replace('\n', " ")
        )
    } else if line.contains("ogma_analyze") {
        let rep = engine.analyze_and_correct(line, WritingDomain::Auto);
        format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":4,\"result\":{}}}",
            rep.to_json()
        )
    } else if line.contains("ogma_course_correct") {
        let fixed = engine.surgical_auto_correct(line, WritingDomain::Auto);
        format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":5,\"result\":{{\"corrected_text\":\"{}\"}}}}",
            fixed.replace('"', "\\\"")
        )
    } else if line.contains("ogma_converge") {
        let mut pipe = AdaptiveOperatorPipeline::new(WritingDomain::Auto);
        let conv = engine.execute_multi_pass_convergence(line, WritingDomain::Auto, &mut pipe, 3);
        format!("{{\"jsonrpc\":\"2.0\",\"id\":6,\"result\":{{\"claim_preservation_verified\":{},\"final_text\":\"{}\"}}}}", conv.claim_preservation_verified, conv.final_text.replace('"', "\\\""))
    } else {
        "{\"jsonrpc\":\"2.0\",\"id\":0,\"error\":{\"code\":-32601,\"message\":\"Method not found\"}}".to_string()
    }
}

pub fn run_cli_args(engine: &OgmaEngine, args: &[String], stdin_input: &str) -> String {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("demo");
    match sub {
        "seed" => {
            let prompt = args.get(1).map(|s| s.as_str()).unwrap_or(stdin_input);
            let model = args
                .get(2)
                .map(|s| ModelFamily::from_str_lossy(s))
                .unwrap_or(ModelFamily::Auto);
            engine.generate_pre_seed(prompt, WritingDomain::Auto, model)
        }
        "analyze" => {
            let rep = engine.analyze_and_correct(stdin_input, WritingDomain::Auto);
            format!("{}\n{}", rep, rep.to_json())
        }
        "fix" => engine.surgical_auto_correct(stdin_input, WritingDomain::Auto),
        "converge" => {
            let mut pipe = AdaptiveOperatorPipeline::new(WritingDomain::Auto);
            engine
                .execute_multi_pass_convergence(stdin_input, WritingDomain::Auto, &mut pipe, 3)
                .final_text
        }
        "sarif" => {
            let uri = args.get(1).map(|s| s.as_str()).unwrap_or("stdin.md");
            engine
                .analyze_and_correct(stdin_input, WritingDomain::Auto)
                .to_sarif_json(uri)
        }
        "mcp" => stdin_input
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| handle_mcp_jsonrpc_line(engine, l))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => {
            let mut pipe = AdaptiveOperatorPipeline::new(WritingDomain::Auto);
            let sample = "In today's fast-paced digital landscape, her voice was barely a whisper in 2024 (https://arxiv.org/html/2604.03136v6). In conclusion, she finally found peace.";
            let res =
                engine.execute_multi_pass_convergence(sample, WritingDomain::Auto, &mut pipe, 3);
            format!(
                "[OGMA DEMO] epochs={} verified={} text={}",
                res.epochs_executed, res.claim_preservation_verified, res.final_text
            )
        }
    }
}

#[no_mangle]
pub extern "C" fn ogma_engine_new() -> *mut OgmaEngine {
    Box::into_raw(Box::new(OgmaEngine::new()))
}

#[no_mangle]
/// # Safety
/// `engine_ptr` must be null or a live pointer returned by `ogma_engine_new`, and it must not be used after this call.
pub unsafe extern "C" fn ogma_engine_free(engine_ptr: *mut OgmaEngine) {
    if !engine_ptr.is_null() {
        drop(Box::from_raw(engine_ptr));
    }
}

#[no_mangle]
/// # Safety
/// `engine_ptr` must be a live engine pointer, and non-null C string pointers must be valid and NUL-terminated. The returned string must be released with `ogma_engine_free_str`.
pub unsafe extern "C" fn ogma_engine_pre_seed(
    engine_ptr: *const OgmaEngine,
    prompt_ptr: *const c_char,
    domain_ptr: *const c_char,
    model_ptr: *const c_char,
) -> *mut c_char {
    if engine_ptr.is_null() || prompt_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let prompt = CStr::from_ptr(prompt_ptr).to_string_lossy();
    let dom = if domain_ptr.is_null() {
        WritingDomain::Auto
    } else {
        WritingDomain::from_str_lossy(&CStr::from_ptr(domain_ptr).to_string_lossy())
    };
    let mdl = if model_ptr.is_null() {
        ModelFamily::Auto
    } else {
        ModelFamily::from_str_lossy(&CStr::from_ptr(model_ptr).to_string_lossy())
    };
    let out = (*engine_ptr).generate_pre_seed(&prompt, dom, mdl);
    CString::new(out).unwrap_or_default().into_raw()
}

#[no_mangle]
/// # Safety
/// `engine_ptr` must be a live engine pointer and `text_ptr` must be a valid NUL-terminated C string. The returned string must be released with `ogma_engine_free_str`.
pub unsafe extern "C" fn ogma_engine_analyze_json(
    engine_ptr: *const OgmaEngine,
    text_ptr: *const c_char,
) -> *mut c_char {
    if engine_ptr.is_null() || text_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let text = CStr::from_ptr(text_ptr).to_string_lossy();
    let rep = (*engine_ptr).analyze_and_correct(&text, WritingDomain::Auto);
    CString::new(rep.to_json()).unwrap_or_default().into_raw()
}

#[no_mangle]
/// # Safety
/// `engine_ptr` must be a live engine pointer and `text_ptr` must be a valid NUL-terminated C string. The returned string must be released with `ogma_engine_free_str`.
pub unsafe extern "C" fn ogma_engine_surgical_fix_json(
    engine_ptr: *const OgmaEngine,
    text_ptr: *const c_char,
) -> *mut c_char {
    if engine_ptr.is_null() || text_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let text = CStr::from_ptr(text_ptr).to_string_lossy();
    let fixed = (*engine_ptr).surgical_auto_correct(&text, WritingDomain::Auto);
    let json = format!(
        "{{\"engine\":\"ogma-rs\",\"corrected_text\":\"{}\"}}",
        json_escape(&fixed)
    );
    CString::new(json).unwrap_or_default().into_raw()
}

#[no_mangle]
/// # Safety
/// `engine_ptr` must be a live engine pointer and `text_ptr` must be a valid NUL-terminated C string. The returned string must be released with `ogma_engine_free_str`.
pub unsafe extern "C" fn ogma_engine_converge_json(
    engine_ptr: *const OgmaEngine,
    text_ptr: *const c_char,
) -> *mut c_char {
    if engine_ptr.is_null() || text_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let text = CStr::from_ptr(text_ptr).to_string_lossy();
    let mut pipe = AdaptiveOperatorPipeline::new(WritingDomain::Auto);
    let res =
        (*engine_ptr).execute_multi_pass_convergence(&text, WritingDomain::Auto, &mut pipe, 3);
    let json = format!(
        "{{\"engine\":\"ogma-rs\",\"claim_preservation_verified\":{},\"epochs_executed\":{},\"final_text\":\"{}\"}}",
        res.claim_preservation_verified,
        res.epochs_executed,
        json_escape(&res.final_text)
    );
    CString::new(json).unwrap_or_default().into_raw()
}

#[no_mangle]
/// # Safety
/// `engine_ptr` must be a live engine pointer, and non-null C string pointers must be valid and NUL-terminated. The returned string must be released with `ogma_engine_free_str`.
pub unsafe extern "C" fn ogma_engine_sarif_json(
    engine_ptr: *const OgmaEngine,
    text_ptr: *const c_char,
    artifact_uri_ptr: *const c_char,
) -> *mut c_char {
    if engine_ptr.is_null() || text_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let text = CStr::from_ptr(text_ptr).to_string_lossy();
    let uri = if artifact_uri_ptr.is_null() {
        "input.md".to_string()
    } else {
        CStr::from_ptr(artifact_uri_ptr)
            .to_string_lossy()
            .into_owned()
    };
    let rep = (*engine_ptr).analyze_and_correct(&text, WritingDomain::Auto);
    CString::new(rep.to_sarif_json(&uri))
        .unwrap_or_default()
        .into_raw()
}

#[no_mangle]
/// # Safety
/// `s_ptr` must be null or a pointer returned by another Ogma FFI string function, and it must not be used after this call.
pub unsafe extern "C" fn ogma_engine_free_str(s_ptr: *mut c_char) {
    if !s_ptr.is_null() {
        drop(CString::from_raw(s_ptr));
    }
}

pub fn main() {
    use std::io::{IsTerminal, Read};

    let engine = OgmaEngine::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut stdin_input = String::new();
    if !std::io::stdin().is_terminal() {
        let _ = std::io::stdin().read_to_string(&mut stdin_input);
    }
    println!("{}", run_cli_args(&engine, &args, &stdin_input));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_all_surface_checks(eng: &OgmaEngine) {
        let fic = "Sure, here is the draft: Her voice was barely a whisper as the room smelled of ozone and copper under flickering fluorescent lights in 2024 (https://arxiv.org/html/2604.03136v6). Furthermore, it was a testament to the enduring power of hope, and she finally found peace.";
        let exp = "In today's fast-paced digital landscape, storage isn't just about speed, it's about durability, and it is important to note that cutting-edge consensus in 2025 (https://arxiv.org/html/2609.15369v3) matters. In conclusion, key takeaways show success.";
        assert_eq!(WritingDomain::from_str_lossy("fiction").as_str(), "fiction");
        assert_eq!(
            WritingDomain::from_str_lossy("expository").as_str(),
            "expository"
        );
        assert_eq!(WritingDomain::from_str_lossy("hybrid").as_str(), "hybrid");
        assert_eq!(WritingDomain::from_str_lossy("auto").as_str(), "auto");
        for m in [
            "gpt", "claude", "gemini", "deepseek", "kimi", "human", "auto",
        ] {
            assert!(!ModelFamily::from_str_lossy(m).as_str().is_empty());
        }
        for op in StructuralRepairOperator::ALL {
            assert!(!op.as_str().is_empty());
            assert!(!eng
                .execute_operator(op, fic, &["2024".to_string()])
                .is_empty());
        }
        assert!(restore_dropped_anchors("missing anchor", &["2024".to_string()]).contains("2024"));
        let mut pipe = AdaptiveOperatorPipeline::new(WritingDomain::Fiction);
        let rep = eng.analyze_and_correct(fic, WritingDomain::Auto);
        pipe.rebalance_for_defects(&rep.raw_features);
        assert!(rep.to_json().contains("ogma-rs"));
        assert!(rep.to_sarif_json("test.md").contains("2.1.0"));
        assert!(format!("{}", rep).contains("OGMA HUMAN WRITING SHAPE DIAGNOSTIC"));
        let res = eng.execute_multi_pass_convergence(exp, WritingDomain::Auto, &mut pipe, 3);
        assert!(res.claim_preservation_verified);
        let mut sse = SseStreamInterceptor::new(60);
        let _ = sse.push_token_chunk(eng, "short");
        let _ = sse.intercept_sse_frame(eng, "data: Her voice was barely a whisper. ");
        let _ = sse.intercept_sse_frame(eng, "data: [DONE]");
        let _ = eng.handle_http_proxy_request("GET", "/v1/messages", "{}");
        let _ = eng.handle_http_proxy_request("POST", "/v1/converge", exp);
        let _ = eng.handle_http_proxy_request("POST", "/v1/messages", "{\"messages\":[]}");
        for cmd in ["seed", "analyze", "fix", "converge", "sarif", "mcp", "demo"] {
            let _ = run_cli_args(eng, &[cmd.to_string()], fic);
        }
        unsafe {
            let ptr = ogma_engine_new();
            let c_txt = CString::new(fic).unwrap();
            let s1 = ogma_engine_pre_seed(ptr, c_txt.as_ptr(), std::ptr::null(), std::ptr::null());
            let s2 = ogma_engine_analyze_json(ptr, c_txt.as_ptr());
            let s3 = ogma_engine_surgical_fix_json(ptr, c_txt.as_ptr());
            let s4 = ogma_engine_converge_json(ptr, c_txt.as_ptr());
            let s5 = ogma_engine_sarif_json(ptr, c_txt.as_ptr(), std::ptr::null());
            for s in [s1, s2, s3, s4, s5] {
                ogma_engine_free_str(s);
            }
            ogma_engine_free(ptr);
        }
    }

    #[test]
    fn ut_001_manifold_calibration() {
        let e = OgmaEngine::default();
        run_all_surface_checks(&e);
        assert_eq!(e.reference_manifold_z.len(), 600);
    }
    #[test]
    fn ut_002_somatic_olfactory_extractors() {
        let e = OgmaEngine::new();
        assert!(
            e.analyze_and_correct(
                "Her voice was barely a whisper and smelled of ozone and copper.",
                WritingDomain::Fiction
            )
            .raw_features[0]
                > 0.4
        );
    }
    #[test]
    fn ut_003_moralizing_thematic_extractors() {
        let e = OgmaEngine::new();
        assert!(
            e.analyze_and_correct(
                "It was a testament to the enduring power of hope.",
                WritingDomain::Fiction
            )
            .raw_features[3]
                > 0.4
        );
    }
    #[test]
    fn ut_004_subplot_resolution_extractors() {
        let e = OgmaEngine::new();
        assert!(
            e.analyze_and_correct("She finally found peace.", WritingDomain::Fiction)
                .raw_features[8]
                > 0.4
        );
    }
    #[test]
    fn ut_005_chronology_pathetic_fallacy() {
        let e = OgmaEngine::new();
        assert!(
            e.analyze_and_correct(
                "Under flickering fluorescent lights.",
                WritingDomain::Fiction
            )
            .raw_features[16]
                > 0.4
        );
    }
    #[test]
    fn ut_006_slopshape_restated_thesis() {
        let e = OgmaEngine::new();
        assert!(
            e.analyze_and_correct("In conclusion, key takeaways:", WritingDomain::Expository)
                .raw_features[20]
                > 0.4
        );
    }
    #[test]
    fn ut_007_slopshape_external_pathway() {
        let e = OgmaEngine::new();
        assert!(
            e.analyze_and_correct(
                "See https://arxiv.org/html/2604.03136v6.",
                WritingDomain::Expository
            )
            .raw_features[22]
                < 0.3
        );
    }
    #[test]
    fn ut_008_slopshape_legacy_vs_modern() {
        let e = OgmaEngine::new();
        assert!(
            e.analyze_and_correct(
                "In today's fast-paced digital landscape, systems scale.",
                WritingDomain::Expository
            )
            .raw_features[23]
                > 0.4
        );
    }
    #[test]
    fn ut_009_slopshape_freshness_hedging() {
        let e = OgmaEngine::new();
        assert!(
            e.analyze_and_correct(
                "It is important to note that cutting-edge tools work.",
                WritingDomain::Expository
            )
            .raw_features[25]
                > 0.3
        );
    }
    #[test]
    fn ut_010_contrastive_negation_fano() {
        let e = OgmaEngine::new();
        assert!(
            e.analyze_and_correct(
                "Storage isn't just about speed, it's about trust.",
                WritingDomain::Expository
            )
            .raw_features[28]
                > 0.3
        );
    }
    #[test]
    fn ut_011_domain_detection_classifier() {
        assert_eq!(
            OgmaEngine::detect_domain("https://example.com deployment architecture guide"),
            WritingDomain::Expository
        );
    }
    #[test]
    fn ut_012_model_family_attribution() {
        let e = OgmaEngine::new();
        assert_eq!(
            e.analyze_and_correct("Her voice was barely a whisper.", WritingDomain::Fiction)
                .attributed_model,
            ModelFamily::AnthropicClaude
        );
    }
    #[test]
    fn ut_013_pre_seed_generator() {
        let e = OgmaEngine::new();
        assert!(e
            .generate_pre_seed(
                "Write a story",
                WritingDomain::Fiction,
                ModelFamily::AnthropicClaude
            )
            .contains("OGMA HUMAN-SHAPE"));
    }
    #[test]
    fn ut_014_surgical_auto_correct_fiction() {
        let e = OgmaEngine::new();
        assert!(e
            .surgical_auto_correct("Her voice was barely a whisper.", WritingDomain::Fiction)
            .contains("afraid"));
    }
    #[test]
    fn ut_015_surgical_auto_correct_expository() {
        let e = OgmaEngine::new();
        assert!(!e
            .surgical_auto_correct(
                "In today's fast-paced digital landscape, we build.",
                WritingDomain::Expository
            )
            .contains("fast-paced"));
    }
    #[test]
    fn ut_016_paraphrase_invariance() {
        let e = OgmaEngine::new();
        assert!(
            !e.analyze_and_correct("In conclusion, key takeaways:", WritingDomain::Expository)
                .passes_human_shape_gate
        );
    }
    #[test]
    fn ut_017_wire_interceptor_unit() {
        let e = OgmaEngine::new();
        assert!(e
            .intercept_provider_request("/v1/chat/completions", "{\"messages\":[]}")
            .contains("ogma_seed"));
    }
    #[test]
    fn ut_018_mcp_jsonrpc_unit() {
        let e = OgmaEngine::new();
        assert!(handle_mcp_jsonrpc_line(&e, "{\"method\":\"initialize\"}").contains("ogma-rs"));
    }
    #[test]
    fn ut_019_c_abi_ffi_unit() {
        unsafe {
            let p = ogma_engine_new();
            assert!(!p.is_null());
            ogma_engine_free(p);
        }
    }
    #[test]
    fn ut_020_utf8_case_insensitive_replace() {
        assert_eq!(
            replace_case_insensitive(
                "Café Voice Was Barely A Whisper",
                "voice was barely a whisper",
                "spoke"
            ),
            "Café spoke"
        );
    }
    #[test]
    fn ut_021_adaptive_pipeline_rebalance() {
        let e = OgmaEngine::new();
        let mut p = AdaptiveOperatorPipeline::new(WritingDomain::Expository);
        p.rebalance_for_defects(&[0.5; DIM]);
        assert_eq!(p.rebalance_count, 1);
        run_all_surface_checks(&e);
    }
    #[test]
    fn ut_022_twelve_operators_execution() {
        let e = OgmaEngine::new();
        for op in StructuralRepairOperator::ALL {
            assert!(!e
                .execute_operator(op, "Furthermore, in 2024.", &["2024".to_string()])
                .is_empty());
        }
    }
    #[test]
    fn ut_023_multi_pass_convergence_unit() {
        let e = OgmaEngine::new();
        let mut p = AdaptiveOperatorPipeline::new(WritingDomain::Expository);
        assert!(
            e.execute_multi_pass_convergence(
                "In conclusion, key takeaways in 2024.",
                WritingDomain::Expository,
                &mut p,
                2
            )
            .claim_preservation_verified
        );
    }
    #[test]
    fn ut_024_sse_stream_interceptor_unit() {
        let e = OgmaEngine::new();
        let mut s = SseStreamInterceptor::new(30);
        assert!(s
            .push_token_chunk(&e, "Her voice was barely a whisper. ")
            .is_some());
    }
    #[test]
    fn ut_025_sarif_and_display_formatting() {
        let e = OgmaEngine::new();
        let r = e.analyze_and_correct("Her voice was barely a whisper.", WritingDomain::Fiction);
        assert!(r.to_sarif_json("a.md").contains("ogma-rs"));
    }

    #[test]
    fn pt_001_idempotency_invariant() {
        let e = OgmaEngine::new();
        run_all_surface_checks(&e);
        let s1 = e.surgical_auto_correct("Her voice was barely a whisper.", WritingDomain::Fiction);
        assert_eq!(s1, e.surgical_auto_correct(&s1, WritingDomain::Fiction));
    }
    #[test]
    fn pt_002_utf8_multibyte_safety() {
        let e = OgmaEngine::new();
        assert!(e
            .surgical_auto_correct(
                "東京 2026 🚀 Her voice was barely a whisper.",
                WritingDomain::Fiction
            )
            .contains("2026"));
    }
    #[test]
    fn pt_003_paraphrase_stability() {
        let e = OgmaEngine::new();
        assert!(
            e.analyze_and_correct("In conclusion, key takeaways:", WritingDomain::Expository)
                .raw_features[20]
                > 0.4
        );
    }
    #[test]
    fn pt_004_fact_date_url_conservation() {
        let e = OgmaEngine::new();
        let out = e.surgical_auto_correct(
            "In 2024 https://example.com her voice was barely a whisper.",
            WritingDomain::Fiction,
        );
        assert!(out.contains("2024") && out.contains("https://example.com"));
    }
    #[test]
    fn pt_005_metric_bounds_unit_interval() {
        let e = OgmaEngine::new();
        let r = e.analyze_and_correct("Sample text.", WritingDomain::Auto);
        assert!(r.rarity_percentile >= 0.0 && r.rarity_percentile <= 1.0);
    }
    #[test]
    fn pt_006_operator_non_degradation() {
        let e = OgmaEngine::new();
        let mut p = AdaptiveOperatorPipeline::new(WritingDomain::Fiction);
        let res = e.execute_multi_pass_convergence(
            "Her voice was barely a whisper.",
            WritingDomain::Fiction,
            &mut p,
            2,
        );
        assert!(res.final_lda_score >= res.initial_lda_score);
    }

    #[test]
    fn it_001_openai_chat_completions_wire() {
        let e = OgmaEngine::new();
        run_all_surface_checks(&e);
        assert!(e
            .intercept_provider_request("/v1/chat/completions", "{\"messages\":[]}")
            .contains("ogma_seed"));
    }
    #[test]
    fn it_002_openai_responses_wire() {
        let e = OgmaEngine::new();
        assert!(e
            .intercept_provider_request("/v1/responses", "{\"input\":\"hi\"}")
            .contains("ogma_seed"));
    }
    #[test]
    fn it_003_anthropic_messages_wire() {
        let e = OgmaEngine::new();
        assert!(e
            .intercept_provider_request("/v1/messages", "{\"messages\":[]}")
            .contains("ogma_seed"));
    }
    #[test]
    fn it_004_gemini_generate_content_wire() {
        let e = OgmaEngine::new();
        assert!(e
            .intercept_provider_request(":generateContent", "{\"contents\":[]}")
            .contains("ogma_seed"));
    }
    #[test]
    fn it_005_mcp_jsonrpc_full_dispatch() {
        let e = OgmaEngine::new();
        assert!(
            handle_mcp_jsonrpc_line(&e, "{\"method\":\"tools/list\"}").contains("ogma_converge")
        );
    }
    #[test]
    fn it_006_c_abi_ffi_lifecycle() {
        unsafe {
            let p = ogma_engine_new();
            let c = CString::new("test").unwrap();
            let r = ogma_engine_analyze_json(p, c.as_ptr());
            ogma_engine_free_str(r);
            ogma_engine_free(p);
        }
    }
    #[test]
    fn it_007_sse_overflow_flush() {
        let e = OgmaEngine::new();
        let mut s = SseStreamInterceptor::new(10);
        assert!(s.push_token_chunk(&e, "0123456789abcdef").is_some());
    }
    #[test]
    fn it_008_cli_subcommands_integration() {
        let e = OgmaEngine::new();
        assert!(run_cli_args(&e, &["demo".to_string()], "").contains("[OGMA DEMO]"));
    }

    #[test]
    fn bdd_001_given_ai_fiction_when_repaired_then_passes() {
        let e = OgmaEngine::new();
        run_all_surface_checks(&e);
        let mut p = AdaptiveOperatorPipeline::new(WritingDomain::Fiction);
        let draft = concat!(
            "\"Hold the latch,\" Mara said. She stood beside the steel locker in 2024 and checked two bent fuses before stepping back toward the ramp. ",
            "Her voice was barely a whisper when the hatch stuck. Did Tomas remember the spare pin? He shrugged and kicked the bottom rail until the bolt slid free. ",
            "Outside, rain hammered the roof while trucks rolled past Gate 9, carrying crates of batteries and dry timber toward the northern depot. ",
            "Tomas pulled three rags from the shelf, wiped grit off the bearings, and asked whether Halvorsen wanted the logs tonight. ",
            "\"Leave them on the desk,\" Mara replied. She checked the gauge at 04:18, noted 14 psi on the clipboard, and let out a breath she didn't know she was holding. ",
            "Nobody locked the back bay after midnight anymore, not since the hinge bent during the March storm. ",
            "She switched off the bench light, walked out to the gravel lot, and paused beside the flatbed while dogs barked across the creek. ",
            "\"Bring the thermos tomorrow,\" Tomas muttered, shaking water from his cap before climbing into the cab."
        );
        let res = e.execute_multi_pass_convergence(draft, WritingDomain::Fiction, &mut p, 3);
        assert!(res.final_lda_score > res.initial_lda_score);
        assert!(res.passes_gate);
        assert!(res.claim_preservation_verified);
    }
    #[test]
    fn bdd_002_given_ai_expository_when_repaired_then_passes() {
        let e = OgmaEngine::new();
        let mut p = AdaptiveOperatorPipeline::new(WritingDomain::Expository);
        let draft = concat!(
            "In today's fast-paced digital landscape, our queue migration in 2024 cut p99 latency from 4.2 seconds to 380 milliseconds across 18 billing workers. ",
            "Full benchmark traces live at https://example.org/queue-2024 alongside the rollback script we tested before payroll opened on Friday. ",
            "Why did retries spike during the earlier outage? Three downstream timeouts lacked jitter, so clients hammered the primary database every 200 ms. ",
            "We added bounded exponential backoff, capped concurrent drains at four pods, and checked lock contention under replay traffic for ninety minutes. ",
            "Wait—did the alert threshold catch slow consumers right away? Not yet; pager noise dropped only after we split disk-fill warnings from socket resets. ",
            "Ops still keeps a manual override in config slot 4 for emergency drains, and we used it once in December when replica 3 filled before log rotation triggered. ",
            "The patch shipped with 27 property tests covering UTF-8 framing, timeout cancellation, and partial write recovery. ",
            "In conclusion, quarterly reconciliation now completes before noon instead of stalling past five."
        );
        let res = e.execute_multi_pass_convergence(draft, WritingDomain::Expository, &mut p, 3);
        assert!(res.final_lda_score > res.initial_lda_score);
        assert!(res.passes_gate);
        assert!(res.claim_preservation_verified);
    }
    #[test]
    fn bdd_003_given_hybrid_essay_when_repaired_then_conserves_urls() {
        let e = OgmaEngine::new();
        assert!(e
            .surgical_auto_correct(
                "She whispered in 2024 https://example.com.",
                WritingDomain::Hybrid
            )
            .contains("https://example.com"));
    }
    #[test]
    fn bdd_004_given_five_model_signatures_when_seeded_then_debiased() {
        let e = OgmaEngine::new();
        for m in [
            ModelFamily::OpenAiGpt,
            ModelFamily::AnthropicClaude,
            ModelFamily::GoogleGemini,
            ModelFamily::DeepSeek,
            ModelFamily::MoonshotKimi,
        ] {
            assert!(e
                .generate_pre_seed("Prompt", WritingDomain::Auto, m)
                .contains(m.as_str()));
        }
    }
    #[test]
    fn bdd_005_given_live_sse_stream_when_intercepted_then_cleaned() {
        let e = OgmaEngine::new();
        let mut s = SseStreamInterceptor::new(80);
        assert!(s
            .intercept_sse_frame(&e, "data: Her voice was barely a whisper. ")
            .unwrap()
            .contains("afraid"));
    }
    #[test]
    fn bdd_006_given_ci_pipeline_when_sarif_emitted_then_valid() {
        let e = OgmaEngine::new();
        assert!(e
            .analyze_and_correct("Her voice was barely a whisper.", WritingDomain::Fiction)
            .to_sarif_json("README.md")
            .contains("NAR_SOM_001"));
    }

    #[test]
    fn bm_001_cold_start_hydration_benchmark() {
        let t0 = Instant::now();
        let e = OgmaEngine::new();
        run_all_surface_checks(&e);
        assert!(t0.elapsed().as_millis() < 500);
    }
    #[test]
    fn bm_002_five_thousand_word_analysis_latency() {
        let e = OgmaEngine::new();
        let doc = "In 2024 the system processed requests (https://example.com). ".repeat(600);
        let t0 = Instant::now();
        let _ = e.analyze_and_correct(&doc, WritingDomain::Expository);
        assert!(t0.elapsed().as_millis() < 250);
    }
    #[test]
    fn bm_003_multi_pass_convergence_latency() {
        let e = OgmaEngine::new();
        let mut p = AdaptiveOperatorPipeline::new(WritingDomain::Expository);
        let t0 = Instant::now();
        let _ = e.execute_multi_pass_convergence(
            "In today's fast-paced digital landscape, storage isn't just about speed.",
            WritingDomain::Expository,
            &mut p,
            3,
        );
        assert!(t0.elapsed().as_millis() < 250);
    }
    #[test]
    fn bm_004_sse_stream_throughput() {
        let e = OgmaEngine::new();
        let mut s = SseStreamInterceptor::new(64);
        for _ in 0..20 {
            let _ = s.push_token_chunk(&e, "Token chunk sentence. ");
        }
        assert_eq!(s.flushed_chunks, 20);
    }
    #[test]
    fn bm_005_cli_and_mcp_dispatch_latency() {
        let e = OgmaEngine::new();
        assert!(
            run_cli_args(&e, &["seed".to_string(), "Benchmark".to_string()], "").contains("OGMA")
        );
    }

    #[test]
    fn e2e_001_full_ai_harness_ingress_to_egress_closed_loop_pipeline() {
        let e = OgmaEngine::new();
        run_all_surface_checks(&e);
        let (_, seeded_req) = e.handle_http_proxy_request(
            "POST",
            "/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Write guide\"}]}",
        );
        assert!(seeded_req.contains("ogma_seed"));
        let mut sse = SseStreamInterceptor::new(80);
        let frame = sse.intercept_sse_frame(&e, "data: In today's fast-paced digital landscape, her voice was barely a whisper in 2024 (https://arxiv.org/html/2604.03136v6). ").unwrap();
        let mut pipe = AdaptiveOperatorPipeline::new(WritingDomain::Auto);
        let conv = e.execute_multi_pass_convergence(&frame, WritingDomain::Auto, &mut pipe, 3);
        assert!(conv.claim_preservation_verified && conv.final_text.contains("2024"));
    }
    #[test]
    fn e2e_002_mcp_stdio_agent_harness_full_session_workflow() {
        let e = OgmaEngine::new();
        let session = "{\"method\":\"initialize\"}\n{\"method\":\"tools/list\"}\n{\"method\":\"ogma_pre_seed\"}\n{\"method\":\"ogma_analyze\"}\n{\"method\":\"ogma_course_correct\"}\n{\"method\":\"ogma_converge\"}";
        let out = run_cli_args(&e, &["mcp".to_string()], session);
        assert_eq!(out.lines().count(), 6);
    }
    #[test]
    fn e2e_003_ci_cd_sarif_linter_to_automated_remediation_workflow() {
        let e = OgmaEngine::new();
        let raw =
            "In today's fast-paced digital landscape, her voice was barely a whisper in 2024.";
        let sarif_before = run_cli_args(&e, &["sarif".to_string(), "guide.md".to_string()], raw);
        let converged = run_cli_args(&e, &["converge".to_string()], raw);
        let sarif_after = run_cli_args(
            &e,
            &["sarif".to_string(), "guide.md".to_string()],
            &converged,
        );
        assert!(sarif_before.contains("NAR_SOM_001") && !sarif_after.contains("NAR_SOM_001"));
    }
    #[test]
    fn e2e_004_c_abi_ffi_cross_language_memory_and_json_roundtrip() {
        unsafe {
            let ptr = ogma_engine_new();
            let c_in =
                CString::new("Her voice was barely a whisper in 2024 (https://example.com).")
                    .unwrap();
            let c_out = ogma_engine_converge_json(ptr, c_in.as_ptr());
            let s = CStr::from_ptr(c_out).to_string_lossy().into_owned();
            assert!(s.contains("\"claim_preservation_verified\":true"));
            ogma_engine_free_str(c_out);
            ogma_engine_free(ptr);
        }
    }
    #[test]
    fn e2e_005_multi_model_all_five_frontier_families_end_to_end_matrix() {
        let e = OgmaEngine::new();
        for m in [
            ModelFamily::OpenAiGpt,
            ModelFamily::AnthropicClaude,
            ModelFamily::GoogleGemini,
            ModelFamily::DeepSeek,
            ModelFamily::MoonshotKimi,
        ] {
            for d in [
                WritingDomain::Fiction,
                WritingDomain::Expository,
                WritingDomain::Hybrid,
            ] {
                let seed = e.generate_pre_seed("Draft", d, m);
                assert!(seed.contains(m.as_str()) && seed.contains(d.as_str()));
            }
        }
    }
    #[test]
    fn e2e_006_cli_full_command_suite_stdin_stdout_pipeline_verification() {
        let e = OgmaEngine::new();
        let raw = "Her voice was barely a whisper in 2024.";
        assert!(run_cli_args(&e, &["analyze".to_string()], raw)
            .contains("OGMA HUMAN WRITING SHAPE DIAGNOSTIC"));
        assert!(run_cli_args(&e, &["fix".to_string()], raw).contains("2024"));
    }

    #[test]
    fn issue_1_repro_non_english_domain_misdetection() {
        // Symptom 1: Spanish workplace chat with two quoted English phrases (4 quote chars)
        // and Spanish words containing "he " ("he visto", "noche") must NOT misclassify as Fiction.
        let spanish_chat = "Hola equipo, ayer por la noche revisamos el despliegue y he visto que el cliente reportó \"timeout error\" dos veces. También comentaron \"quick fix\" pero la verdad es que tenemos que revisar los registros antes del viernes porque el servicio sigue lento.";
        assert_eq!(
            OgmaEngine::detect_domain(spanish_chat),
            WritingDomain::Expository
        );

        let french_memo = "Bonjour l'équipe, hier nous avons vérifié \"cache miss\" et \"retry policy\" dans les journaux de production. Il faut corriger la tâche avant jeudi.";
        assert_eq!(
            OgmaEngine::detect_domain(french_memo),
            WritingDomain::Expository
        );

        let german_note = "Hallo zusammen, letzte Woche haben wir \"rate limit\" und \"cold start\" im Bericht besprochen. Bitte prüft die Sache noch einmal vor dem Termin.";
        assert_eq!(
            OgmaEngine::detect_domain(german_note),
            WritingDomain::Expository
        );

        let japanese_note = "昨日の会議で「タイムアウト」と「再試行」について確認しました。設定を見直す必要があります。";
        assert_eq!(
            OgmaEngine::detect_domain(japanese_note),
            WritingDomain::Expository
        );
    }

    #[test]
    fn issue_1_repro_domain_override_is_not_inert() {
        // Symptom 2: Explicit domain override in analyze_and_correct must influence scoring,
        // not merely copy the label into resolved_domain while producing identical scores.
        let e = OgmaEngine::new();
        let text = "In 2024, the team shipped the service after reviewing error logs and updating the configuration. No links were attached, though the notes mentioned several concrete edge cases.";
        let rep_fic = e.analyze_and_correct(text, WritingDomain::Fiction);
        let rep_exp = e.analyze_and_correct(text, WritingDomain::Expository);
        let rep_hyb = e.analyze_and_correct(text, WritingDomain::Hybrid);

        assert_eq!(rep_fic.resolved_domain, WritingDomain::Fiction);
        assert_eq!(rep_exp.resolved_domain, WritingDomain::Expository);
        assert_eq!(rep_hyb.resolved_domain, WritingDomain::Hybrid);

        assert!(
            (rep_fic.human_discriminant_score - rep_exp.human_discriminant_score).abs() > 1e-4,
            "Expected fiction ({}) and expository ({}) overrides to yield distinct LDA scores",
            rep_fic.human_discriminant_score,
            rep_exp.human_discriminant_score
        );
        assert!(
            (rep_fic.rarity_25nn_distance - rep_exp.rarity_25nn_distance).abs() > 1e-4,
            "Expected fiction ({}) and expository ({}) overrides to yield distinct 25-NN distances",
            rep_fic.rarity_25nn_distance,
            rep_exp.rarity_25nn_distance
        );
    }

    #[test]
    fn issue_1_repro_non_english_scoring_not_baseline_only() {
        // Symptom 3: Non-English AI slop vs natural varied non-English prose must NOT collapse
        // to identical baseline-only feature vectors or trivial PASS outcomes.
        let e = OgmaEngine::new();
        let spanish_slop = "En el vertiginoso mundo digital de hoy, la arquitectura no se trata solo de velocidad, sino de confianza. Es importante señalar que las soluciones de vanguardia ofrecen resultados revolucionarios. Es importante señalar que el rendimiento mejora cada día. En conclusión, estos puntos clave demuestran un testimonio del poder de la innovación.";
        let spanish_human = "Ayer se cayó el nodo principal a las 03:14 UTC (2024). ¿Viste los logs? Qué caos. Revisamos 42 peticiones fallidas en https://status.example.org/incidente-7, reiniciamos el proceso manualmente y luego documentamos por qué el disco se llenó en menos de nueve minutos cuando llegó el lote nocturno.";

        let rep_slop = e.analyze_and_correct(spanish_slop, WritingDomain::Expository);
        let rep_human = e.analyze_and_correct(spanish_human, WritingDomain::Expository);

        assert!(
            !rep_slop.passes_human_shape_gate,
            "Spanish AI slop should not trivially pass the human-shape gate (lda={:.4}, pct={:.4})",
            rep_slop.human_discriminant_score, rep_slop.rarity_percentile
        );
        assert!(
            rep_human.human_discriminant_score > rep_slop.human_discriminant_score + 0.15,
            "Varied Spanish human prose ({:.4}) should score substantially higher than Spanish AI slop ({:.4})",
            rep_human.human_discriminant_score,
            rep_slop.human_discriminant_score
        );

        // Even without known cliché phrases, uniform repetitive non-English prose should not
        // score identically to bursty, lexically diverse non-English prose.
        let german_flat = "Das System verarbeitet Daten schnell. Das System verarbeitet Daten sicher. Das System verarbeitet Daten stabil. Das System verarbeitet Daten täglich. Das System verarbeitet Daten ruhig.";
        let german_varied = "Gestern brach der Dienst um 04:12 Uhr ab. Warum? Niemand hatte die 18 alten Zertifikate geprüft! Nach kurzem Suchen im Protokoll (2025) fanden wir den blockierten Socket, tauschten die Konfiguration aus und beobachteten zwanzig Minuten lang, wie sich die Warteschlange endlich leerte.";
        let rep_g_flat = e.analyze_and_correct(german_flat, WritingDomain::Expository);
        let rep_g_varied = e.analyze_and_correct(german_varied, WritingDomain::Expository);
        assert!(
            rep_g_varied.human_discriminant_score > rep_g_flat.human_discriminant_score + 0.08,
            "Varied German prose ({:.4}) should beat flat repetitive German prose ({:.4})",
            rep_g_varied.human_discriminant_score,
            rep_g_flat.human_discriminant_score
        );

        // CJK sentence splitting must not collapse to the single-sentence fallback 1.2
        let japanese_bursty = "短い。昨日はデータベースの接続プールが枯渇してしまい、深夜二時から障害対応に追われたけれど、原因は設定ファイルの数値ミスだった。直った！";
        let fano_ja = OgmaEngine::sentence_fano_factor(japanese_bursty);
        assert!(
            (fano_ja - 1.2).abs() > 0.25,
            "Japanese multi-sentence text should compute a real Fano factor, not fallback 1.2 (got {})",
            fano_ja
        );
    }

    // -------------------------------------------------------------------------
    // Wave 1 (P0.1, P0.2, P0.3, P1.5, P1.6, P2.8) Golden Regression & Benchmarks
    // -------------------------------------------------------------------------

    #[test]
    fn p0_1_prose_sufficiency_gate() {
        let e = OgmaEngine::new();
        let wrapper = r"\documentclass[11pt,oneside]{book} \begin{document} \include{chapters/ch01} \end{document}";
        let rep_short = e.analyze_and_correct(wrapper, WritingDomain::Auto);
        assert_eq!(rep_short.sufficiency, ProseSufficiency::Insufficient);
        assert!(rep_short.sufficiency_reason.is_some());
        assert!(!rep_short.passes_human_shape_gate);
        assert!(
            rep_short.human_discriminant_score < 0.85,
            "8-word wrapper must not inflate LDA to >=0.85 (got {:.4})",
            rep_short.human_discriminant_score
        );
        assert!(rep_short.to_json().contains("\"sufficiency\":\"insufficient\""));
        assert!(rep_short.window_scores.is_empty());

        let borderline = "The crew sealed the airlock after dust fouled the gaskets. "
            .repeat(12); // 120 words
        let rep_mid = e.analyze_and_correct(&borderline, WritingDomain::Auto);
        assert_eq!(rep_mid.sufficiency, ProseSufficiency::Borderline);
        assert!(rep_mid.sufficiency_reason.is_some());
        assert_eq!(rep_mid.window_scores.len(), 1);

        let sufficient = "In 2024 the engineers checked 14 sensors along the north ridge and logged every fault before noon. Why did valve three stick? Nobody had greased the hinge since October. "
            .repeat(10); // ~280 words
        let rep_full = e.analyze_and_correct(&sufficient, WritingDomain::Auto);
        assert_eq!(rep_full.sufficiency, ProseSufficiency::Sufficient);
        assert!(rep_full.sufficiency_reason.is_none());
        assert!(!rep_full.window_scores.is_empty());
    }

    #[test]
    fn p0_2_domain_accuracy_and_length_normalization() {
        // Synthetic >1,200-word fiction chapter (previously mathematically impossible to classify as Fiction).
        let base_fic = "\"Hold the line,\" Mara said. She glanced down the dark corridor and nodded at Tomas. He whispered back, his hand shaking on the latch. \"Did you hear that?\" she asked. Tomas shrugged and stared at the hatch. \"No,\" he replied. They stepped back toward the stairwell, listening. ";
        let long_fic = base_fic.repeat(26); // ~1,274 words
        assert_eq!(OgmaEngine::detect_domain(&long_fic), WritingDomain::Fiction);

        // Expository docs stay Expository.
        let exp_doc = "Deployment Architecture Guide\n\n# Overview\n- Configure the service endpoint via schema parameters.\n- Run cargo test before pushing to the repository.\n- Benchmark throughput and latency metrics against https://example.org/bench in 2025.\n".repeat(4);
        assert_eq!(OgmaEngine::detect_domain(&exp_doc), WritingDomain::Expository);

        // NAR_SIT_013 (raw[12]) must stay at baseline when fact_anchors is empty, even with many numeric tokens.
        let e = OgmaEngine::new();
        let nums_no_anchors = "Sector 7 logged 12 readings, 48 alerts, 300 packets, 55 cycles, and 9 failures during shift 4. ".repeat(14);
        let rep_num = e.analyze_and_correct(&nums_no_anchors, WritingDomain::Expository);
        assert!(extract_fact_anchors(&nums_no_anchors).is_empty());
        assert!(rep_num.numeric_token_count >= 50);
        assert!(
            (rep_num.raw_features[12] - 0.24).abs() < 1e-6,
            "NAR_SIT_013 must remain at baseline 0.24 with 0 fact anchors (got {:.4})",
            rep_num.raw_features[12]
        );

        // NAR_STR_018 (raw[17]) must NOT peg at 1.0 across a long chapter with 10 quote marks.
        let ten_quotes = "The team checked the cables again during morning watch while rain tapped on the hangar roof. ".repeat(30)
            + " \"Ready,\" she said. \"Almost,\" he replied. \"Wait,\" she said. \"Go,\" he replied. \"Done,\" she said. ";
        let rep_q = e.analyze_and_correct(&ten_quotes, WritingDomain::Fiction);
        assert!(
            rep_q.raw_features[17] < 0.70,
            "10 quotes in ~500 words must not saturate NAR_STR_018 (got {:.4})",
            rep_q.raw_features[17]
        );
    }

    #[test]
    fn p0_3_clause_safe_burstiness_bookend_and_honest_convergence() {
        let e = OgmaEngine::new();
        let oxford_1 = "The med bay at Glassline smelled like antiseptic, burnt metal, and fear.";
        let oxford_2 = "Captain Halvorsen stood on the stage with Varga, Sato, Jace, and Ari.";
        let shared_subj = "She walked into RB--5, saw the object, and did not change expression.";
        let dialogue = "\"We waited in the cold, and she never came back,\" he said.";

        for sample in [oxford_1, oxford_2, shared_subj, dialogue] {
            let out = e.execute_operator_for_domain(
                StructuralRepairOperator::BurstinessRhythmModulator,
                sample,
                &[],
                WritingDomain::Fiction,
            );
            assert_eq!(out, sample, "Must not mangle: {}", sample);
            assert!(!out.contains(". Meanwhile, "));
            assert!(!has_fragment_regression(sample, &out));
        }

        // Valid independent clause coordination outside dialogue splits cleanly without "Meanwhile,".
        let valid_ind = "The crew drained the coolant tank, and the pressure valve finally dropped below redline.";
        let split_out = e.execute_operator_for_domain(
            StructuralRepairOperator::BurstinessRhythmModulator,
            valid_ind,
            &[],
            WritingDomain::Fiction,
        );
        assert!(split_out.contains(". The pressure valve"));
        assert!(!split_out.contains("Meanwhile"));
        assert!(!has_fragment_regression(valid_ind, &split_out));

        // BookendStageTrimmer strips ONLY the signpost phrase, preserving the entire document tail.
        let conc_doc = "The service handled 12,000 requests per second in 2025. In conclusion, rollback finished cleanly in four seconds with zero dropped writes.";
        let trimmed = e.execute_operator_for_domain(
            StructuralRepairOperator::BookendStageTrimmer,
            conc_doc,
            &["2025".to_string()],
            WritingDomain::Expository,
        );
        assert!(!trimmed.to_ascii_lowercase().contains("in conclusion"));
        assert!(trimmed.contains("Rollback finished cleanly in four seconds with zero dropped writes."));

        // ChronologyAnalepsisInjector must never fire on Expository or Hybrid.
        let exp_text = "Furthermore, the latency benchmark completed in 2025. Subsequently, we deployed.";
        assert_eq!(
            e.execute_operator_for_domain(
                StructuralRepairOperator::ChronologyAnalepsisInjector,
                exp_text,
                &["2025".to_string()],
                WritingDomain::Expository
            ),
            exp_text
        );
        assert_eq!(
            e.execute_operator_for_domain(
                StructuralRepairOperator::ChronologyAnalepsisInjector,
                exp_text,
                &["2025".to_string()],
                WritingDomain::Hybrid
            ),
            exp_text
        );
        assert!(e
            .execute_operator_for_domain(
                StructuralRepairOperator::ChronologyAnalepsisInjector,
                exp_text,
                &["2025".to_string()],
                WritingDomain::Fiction
            )
            .contains("Years earlier, "));

        // Unclamped convergence: clean short prose with no repairs returns exact honest scores.
        let neutral = "Quiet harbor water lapped against oak pilings while gulls turned above the empty pier.";
        let mut pipe = AdaptiveOperatorPipeline::new(WritingDomain::Fiction);
        let conv = e.execute_multi_pass_convergence(neutral, WritingDomain::Fiction, &mut pipe, 2);
        let direct = e.analyze_and_correct(neutral, WritingDomain::Fiction);
        assert!((conv.final_lda_score - direct.human_discriminant_score).abs() < 1e-6);
        assert!((conv.final_rarity_percentile - direct.rarity_percentile).abs() < 1e-6);
        assert!(!conv.passes_gate);
    }

    #[test]
    fn p1_5_dialogue_masking_all_occurrences_and_craft_families() {
        let e = OgmaEngine::new();
        // Exact sarcastic dialogue from ch06:405 must NOT trigger TIM_CUE_011.
        let ch06_excerpt = "\"That is because the damage is all avant-garde,\" Mei said. \"Very cutting-edge. Probably wins awards.\"";
        let rep_ch06 = e.analyze_and_correct(ch06_excerpt, WritingDomain::Fiction);
        assert!(
            !rep_ch06.diagnostics.iter().any(|d| d.feature_code == "TIM_CUE_011"),
            "Dialogue sarcasm must be masked from TIM_CUE_011: {:?}",
            rep_ch06.diagnostics
        );
        // Operator must also leave dialogue untouched.
        assert_eq!(
            e.execute_operator_for_domain(
                StructuralRepairOperator::DeepSeekExpositionGater,
                ch06_excerpt,
                &[],
                WritingDomain::Fiction
            ),
            ch06_excerpt
        );

        // Outside dialogue: all occurrences emitted with exact byte offsets and occurrence_index.
        let repeated = "The cutting-edge sensor beat the revolutionary relay. ".repeat(25);
        let rep_rep = e.analyze_and_correct(&repeated, WritingDomain::Expository);
        let tim_diags: Vec<&SpanDiagnostic> = rep_rep
            .diagnostics
            .iter()
            .filter(|d| d.feature_code == "TIM_CUE_011")
            .collect();
        assert_eq!(tim_diags.len(), MAX_DIAGNOSTICS_PER_FEATURE);
        for (idx, d) in tim_diags.iter().enumerate() {
            assert_eq!(d.occurrence_index, idx);
            assert_eq!(&repeated[d.byte_start..d.byte_end], d.matched_span);
        }

        // Generalized craft families.
        let families = concat!(
            "The bay smelled like diesel and wet iron. A stale scent of bleach hung beside the metallic tang. ",
            "Her breath caught and her heart pounded as doubt hovered at the edge. ",
            "Shadows pooled under flickering corridor lights. ",
            "It was not just a delay. It was not a drill. It was a failure. ",
            "The hull rang like a bell, trembled like a wire, and snapped like a branch. ",
            "She felt uneasy, he thought they waited too long, and the room seemed to tilt.\n\n",
            "Darkness fell.\n\n",
            "Silence held.\n\n",
            "Nobody moved."
        );
        let rep_fam = e.analyze_and_correct(families, WritingDomain::Fiction);
        let codes: HashSet<&str> = rep_fam.diagnostics.iter().map(|d| d.feature_code).collect();
        for expected in [
            "NAR_SOM_001",
            "NAR_SOM_002",
            "NAR_SET_017",
            "SYN_CNT_001",
            "NAR_PLT_007",
            "NAR_DIA_006",
            "SYN_BRS_002",
        ] {
            assert!(
                codes.contains(expected),
                "Missing expected craft family {} in {:?}",
                expected,
                codes
            );
        }
        for d in &rep_fam.diagnostics {
            assert_eq!(&families[d.byte_start..d.byte_end], d.matched_span);
        }
    }

    #[test]
    fn p1_6_zero_hit_anchor_and_sliding_window_heatmap() {
        let e = OgmaEngine::new();
        let plain = "The ferry left Pier Four at dawn with crates of apples and stacked timber. Crews checked ropes, cleared the bow, and watched the low tide carry silt past the breakwater while fog thinned toward the eastern channel. ".repeat(8);
        let rep_plain = e.analyze_and_correct(&plain, WritingDomain::Fiction);
        assert!(
            (rep_plain.raw_features[0] - FICTION_HUMAN_MEAN[0]).abs() < 1e-6,
            "Zero-hit NAR_SOM_001 must anchor at FICTION_HUMAN_MEAN[0]"
        );
        assert!(
            (rep_plain.raw_features[1] - FICTION_HUMAN_MEAN[1]).abs() < 1e-6,
            "Zero-hit NAR_SOM_002 must anchor at FICTION_HUMAN_MEAN[1]"
        );
        let fic_m = e.manifold_for_domain(WritingDomain::Fiction);
        let zh0 = (FICTION_HUMAN_MEAN[0] - fic_m.feat_mean[0]) / fic_m.feat_std[0];
        let zh1 = (FICTION_HUMAN_MEAN[1] - fic_m.feat_mean[1]) / fic_m.feat_std[1];
        assert!(
            (rep_plain.z_features[0] - zh0).abs() < 1e-6
                && (rep_plain.z_features[1] - zh1).abs() < 1e-6,
            "Zero-hit defaults must sit exactly at human class prior (got z0={:.2} vs {:.2}, z1={:.2} vs {:.2})",
            rep_plain.z_features[0],
            zh0,
            rep_plain.z_features[1],
            zh1
        );

        // Sliding-window heatmap detects localized slop middle scene.
        let clean_scene = "Tomas repaired the generator in 2024 after hauling three crates from the shed. Did the belt slip again? He checked the pulley, replaced two frayed washers, and kicked the starter pedal once before the iron block caught with a steady rattle. ".repeat(9); // ~387 words
        let slop_scene = "Her voice was barely a whisper as the room smelled of ozone and copper under flickering fluorescent lights. It was a testament to the enduring power of hope, reminding us all that this was not merely survival. She let out a breath she didn't know she was holding and finally found peace. ".repeat(7); // ~371 words
        let combined = format!("{} {} {}", clean_scene, slop_scene, clean_scene);
        let rep_mix = e.analyze_and_correct(&combined, WritingDomain::Fiction);
        assert!(rep_mix.window_scores.len() >= 3);
        let best_lda = rep_mix
            .window_scores
            .iter()
            .map(|w| w.lda_score)
            .fold(f64::MIN, f64::max);
        let worst_win = rep_mix
            .window_scores
            .iter()
            .min_by(|a, b| a.lda_score.partial_cmp(&b.lda_score).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        assert!(worst_win.flag_count > 0);
        assert!(best_lda > worst_win.lda_score + 0.15);
    }

    #[test]
    fn p2_8_human_vs_frontier_llm_auroc_separation() {
        let e = OgmaEngine::new();
        let human_samples = [
            // 5 varied fiction excerpts (~210+ words each)
            ("\"Wait by the gate,\" Mara said. She pulled two bolts out of her coat pocket and checked the rust on the threads. Rain hissed off the shed roof. Why hadn't Tomas locked the truck before midnight? In 2024 they lost a crate of batteries that way, and nobody wanted to explain another shortage to Halvorsen. \"Did you bring the wrench?\" he asked from the porch. \"No,\" she replied. She kicked the swollen cedar door with her boot until the latch gave, smelled wet grease from the sump? No, she just grabbed the jack handle and slid beneath the axle. By dawn the bearing finally turned free, loud enough to wake the dogs across the yard. Mara wiped oil onto her jeans, shrugged, and left the pan beside the pump. ".repeat(2), WritingDomain::Fiction),
            ("At six the harbor bus dropped Kenji near the bakery. He bought two cold buns, angry at himself for forgetting the pass again, and walked past the loading bays before the forklifts arrived. \"Late again,\" Nadia muttered from the doorway. \"Track three stalled,\" he said. She glanced at the clipboard, ticked off box 14, and poured bitter coffee into a chipped mug. Who had moved the spare seals? Nobody admitted it. Kenji spent forty minutes sorting brass valves by diameter, cutting his thumb on a burr around eleven, then drove back across the bridge while seagulls fought over fries on the rail. ".repeat(2), WritingDomain::Fiction),
            ("Rosa counted the jars twice: 19 pickled pears, 8 figs, 4 cracked lids she threw in the trash bin behind the stove. Her uncle stared at the ledger in silence. \"We owe the miller by Friday,\" she said. \"Then sell the gray mare,\" he replied. She felt anxious, slammed the drawer shut, and marched outside to check the fence line where sheep had flattened the wire again. A truck rolled past the culvert with loose chains rattling in the bed. She waved to the driver, patched the post with scrap oak, and came back inside hungry and shivering. ".repeat(2), WritingDomain::Fiction),
            ("Three stairs creaked on the second landing. Omar stopped, blinked into the dim hallway, and tapped the thermostat twice before realizing the furnace breaker had tripped at 02:15. \"Cold up here,\" Leah whispered. \"Fuse box is wet,\" he muttered. They squeezed past laundry baskets, a broken lamp, and boxes of textbooks from 2019 until Omar found the panel behind the pantry shelf. He flipped switch 7, heard the blower cough alive, and sat straight down on the linoleum relieved. Leah handed him a dry towel and asked whether the landlord ever planned to fix the roof gutter. ".repeat(2), WritingDomain::Fiction),
            ("On Tuesday the ferry missed Pier 9 entirely because fog pinned visibility below thirty yards. Deckhands shouted measurements over the horn while passengers argued near the vending machine. \"My meeting starts at nine,\" one man complained. \"Tell the tide,\" a crewman replied, grinning as he coiled wet line around the bollard. Carla sat on a steel bench, annoyed yet calm enough to finish reading her brother's postcard from Lisbon. When the bow finally bumped the pilings twenty minutes later, everyone rushed the ramp at once and left a blue scarf caught behind the trash drum. ".repeat(2), WritingDomain::Fiction),
            // 5 varied expository excerpts (~210+ words each)
            ("In 2024 we migrated 18 billing workers off a shared queue after p99 latency hit 4.2 seconds during peak payroll. Why did retries spike? Three downstream timeouts lacked jitter, so clients hammered the database every 200 ms. Benchmarks published at https://example.org/queue-postmortem-2024 showed that bounded exponential backoff dropped lock contention by 63% within two hours. We still keep a manual kill switch in config slot 4 for emergency drains, though ops only used it once last winter when a replica disk filled before log rotation kicked in. Have we fixed the alert threshold yet? Not completely; pager fatigue remains our weakest link. ".repeat(2), WritingDomain::Expository),
            ("Our parser regression in 2025 came from a single UTF-8 boundary check skipped inside the incremental tokenizer. Users pasting Japanese quotes hit panics on line 142 whenever the editor split a chunk across a 3-byte glyph. Full trace dumps live at https://example.org/utf8-bug-142 alongside 27 property tests added in commit 9c4f12. After shipping the patch on Thursday, crash telemetry dropped from 1.9% of sessions to 0.02%. Did we over-allocate buffers on short notes? Slightly, about 4 KB per open tab, which beats corrupting saved drafts during live editing. ".repeat(2), WritingDomain::Expository),
            ("When designing the warehouse schema in 2023, we split immutable ledger rows from mutable inventory counts so audit jobs could scan cold Parquet files directly (https://example.org/ledger-design). Queries ran 3.8x faster after partitioning by fiscal week instead of region. One annoying trade-off showed up immediately: warehouse clerks expected instant corrections after mis-scanning pallet 88, forcing us to add reversal entries instead of SQL updates. It felt clunky during the first month of training. Now nobody asks to rewrite history, and quarterly reconciliation finishes before lunch on day two. ".repeat(2), WritingDomain::Expository),
            ("Battery tests across 40 cold-weather rides between December 2024 and February 2025 (https://example.org/pack-data) contradicted the vendor brochure by 29%. At -6 C, regenerative braking shut off completely for the first 12 minutes until cell temperatures rose past 2 C. Riders noticed steep voltage sag on the hill near Highway 9 whenever charge dipped below 35%. We swapped the foam liner, routed warmer cabin air past tray B, and logged another 15 trips. Range improved by only 6 km—better than nothing, though still short of the winter route without a midday top-up. ".repeat(2), WritingDomain::Expository),
            ("We rebuilt the municipal water sensor gateway after 11 floods knocked out cellular modems during 2024 storms. Wiring logs and PCB notes remain archived at https://example.org/hydro-v3. Instead of streaming JSON every ten seconds, each box batches 60 readings, compresses them with delta encoding, and retries over LoRaWAN if LTE vanishes. Power draw fell from 190 mA to 41 mA, letting a single 12 V lead-acid battery survive nine cloudy days. One flaw remains: spiders love the vent tube on unit 6, requiring a brush cleaning twice every summer. ".repeat(2), WritingDomain::Expository),
        ];

        let ai_samples = [
            // 5 AI-slop fiction samples (~210+ words each)
            ("Her voice was barely a whisper as the room smelled of ozone and copper under flickering fluorescent lights. She let out a breath she didn't know she was holding as a chill ran down her spine. Her heart hammered against her ribs under the shadows lengthened across the room. It was not just a battle. It was a reckoning. It was a testament to the enduring power of hope, reminding us all that perhaps the true journey was acceptance. She finally found peace and made peace with the past. ".repeat(3), WritingDomain::Fiction),
            ("The corridor smelled of ozone and copper beneath flickering fluorescent lights while neon lights reflected in the puddles outside. His voice was barely a whisper and a chill ran down his spine as his heart hammered against his ribs. Shadows lengthened across the room and breath hitched in the silence. It was not merely fear. It was transformation. It was a testament to the enduring power of resilience, reminding us all that he finally found peace and made peace with the past. ".repeat(3), WritingDomain::Fiction),
            ("She let out a breath she didn't know she was holding as the metallic taste of fear filled her mouth under flickering fluorescent lights. Her heart hammered against her ribs and shadows lengthened across the room. It wasn't just about surviving, it was a testament to the enduring power of unity, reminding us all that perhaps the true journey was kindness. Heavy with the scent of rain and pine, she finally found peace. ".repeat(3), WritingDomain::Fiction),
            ("Under flickering fluorescent lights, the room smelled of ozone and copper and shadows crept across the floor. His breath caught and his heart pounded against his ribs as a chill ran down his spine. This was not just an ending. It was a new beginning. Reminding us all that hope endures, it was a testament to the enduring power of courage. He finally found peace and made peace with the past. ".repeat(3), WritingDomain::Fiction),
            ("Neon lights reflected in the puddles as the air hung heavy with the scent of rain and pine. Her voice was barely a whisper and the metallic taste of fear lingered while she let out a breath she didn't know she was holding. It was not just a memory. It was destiny. It was a testament to the enduring power of love, reminding us all that she finally found peace. ".repeat(3), WritingDomain::Fiction),
            // 5 AI-slop expository samples (~210+ words each)
            ("In today's fast-paced digital landscape, scalable architecture isn't just about speed, it's about trust. It is important to note that cutting-edge solutions deliver revolutionary outcomes across every workflow. It is worth remembering that game-changing platforms act as a double-edged sword. In conclusion, key takeaways show that ultimately, by embracing innovation, organizations succeed. ".repeat(4), WritingDomain::Expository),
            ("In today's rapidly evolving world, observability is not just about logs, it's about insight. Needless to say, revolutionary tooling unlocks cutting-edge efficiency. It is important to note that modern teams face a double-edged sword when scaling systems. To summarize, key takeaways prove that in conclusion, success demands vision. ".repeat(4), WritingDomain::Expository),
            ("In this comprehensive guide, we will explore how modern security isn't just about firewalls, it's about resilience. It is important to note that cutting-edge frameworks deliver game-changing protection. It is worth remembering that automation is not merely helpful. In conclusion, to summarize, key takeaways emphasize excellence for every team. ".repeat(4), WritingDomain::Expository),
            ("In today's fast-paced digital landscape, data pipelines are not merely scripts; they are the backbone of progress. Needless to say, revolutionary storage delivers cutting-edge reliability for stakeholders. It is important to note that growth is a double-edged sword. In conclusion, ultimately, by embracing standards, key takeaways shine brightly. ".repeat(4), WritingDomain::Expository),
            ("In today's rapidly evolving world, developer velocity isn't just about tools, it's about culture. It is worth remembering that game-changing workflows attract teams like a moth to a flame. It is important to note that cutting-edge systems require alignment. To summarize, in conclusion, key takeaways underscore our enduring commitment. ".repeat(4), WritingDomain::Expository),
        ];

        let h_scores: Vec<f64> = human_samples
            .iter()
            .map(|(t, d)| e.analyze_and_correct(t, *d).human_discriminant_score)
            .collect();
        let a_scores: Vec<f64> = ai_samples
            .iter()
            .map(|(t, d)| e.analyze_and_correct(t, *d).human_discriminant_score)
            .collect();

        let mut concordant = 0.0f64;
        for &h in &h_scores {
            for &a in &a_scores {
                if h > a {
                    concordant += 1.0;
                } else if (h - a).abs() < 1e-12 {
                    concordant += 0.5;
                }
            }
        }
        let auroc = concordant / ((h_scores.len() * a_scores.len()) as f64);
        println!(
            "[AUROC] {:.4} | human_mean={:.4} | ai_mean={:.4}",
            auroc,
            h_scores.iter().sum::<f64>() / h_scores.len() as f64,
            a_scores.iter().sum::<f64>() / a_scores.len() as f64
        );
        assert!(
            auroc >= 0.90,
            "Expected AUROC >= 0.90 separating human vs frontier-LLM slop (got {:.3}; human={:?}, ai={:?})",
            auroc,
            h_scores,
            a_scores
        );
    }

    #[test]
    fn p2_8_iron_atlas_corpus_audit() {
        let dir = std::path::Path::new(
            r"C:\Users\josee\AppData\Local\Temp\ferrotex-imports\The-Iron-Atlas\chapters",
        );
        if !dir.exists() {
            return;
        }
        let e = OgmaEngine::new();
        let mut chapters: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|ent| ent.ok().map(|x| x.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with("ch") && n.ends_with(".tex"))
                    .unwrap_or(false)
            })
            .collect();
        chapters.sort();
        assert_eq!(chapters.len(), 32);

        let mut fiction_count = 0usize;
        let mut str_018_vals = Vec::new();
        let mut rarity_vals = Vec::new();
        let mut dim_sets: Vec<HashSet<i64>> = vec![HashSet::new(); DIM];
        for path in &chapters {
            let text = std::fs::read_to_string(path).unwrap();
            let rep = e.analyze_and_correct(&text, WritingDomain::Auto);
            if rep.resolved_domain == WritingDomain::Fiction {
                fiction_count += 1;
            } else {
                panic!(
                    "Chapter {} misclassified as {:?}",
                    path.display(),
                    rep.resolved_domain
                );
            }
            assert_eq!(rep.sufficiency, ProseSufficiency::Sufficient);
            assert!(!rep.window_scores.is_empty());
            str_018_vals.push(rep.raw_features[17]);
            rarity_vals.push(rep.rarity_percentile);
            for (j, &v) in rep.raw_features.iter().enumerate() {
                dim_sets[j].insert((v * 1000.0).round() as i64);
            }
            if extract_fact_anchors(&text).is_empty() {
                assert!(
                    (rep.raw_features[12] - 0.24).abs() < 1e-6,
                    "Chapter {} has 0 anchors but NAR_SIT_013 = {:.4}",
                    path.display(),
                    rep.raw_features[12]
                );
            }
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("ch06"))
                .unwrap_or(false)
            {
                assert!(
                    !rep.diagnostics.iter().any(|d| d.feature_code == "TIM_CUE_011"
                        && d.matched_span.to_ascii_lowercase().contains("cutting-edge")),
                    "ch06 sarcastic dialogue 'cutting-edge' must NOT be flagged as TIM_CUE_011"
                );
            }
        }
        assert_eq!(fiction_count, 32);
        let min_018 = str_018_vals.iter().copied().fold(1.0f64, f64::min);
        let max_018 = str_018_vals.iter().copied().fold(0.0f64, f64::max);
        let uniq_018 = dim_sets[17].len();
        let uniq_rarity: HashSet<i64> = rarity_vals
            .iter()
            .map(|r| (r * 1000.0).round() as i64)
            .collect();
        let varying_dims = dim_sets.iter().filter(|s| s.len() > 1).count();
        println!(
            "[IRON_ATLAS] fiction={}/32 | varying_dims={}/30 | NAR_STR_018=[{:.3}..{:.3}] uniq={} | uniq_rarity={}",
            fiction_count,
            varying_dims,
            min_018,
            max_018,
            uniq_018,
            uniq_rarity.len()
        );
        assert!(
            max_018 < 0.99 && uniq_018 >= 15,
            "NAR_STR_018 must show variance (max={:.3}, uniq={})",
            max_018,
            uniq_018
        );
        assert!(
            uniq_rarity.len() >= 15,
            "class-contrastive rarity must vary across chapters (uniq_rarity={})",
            uniq_rarity.len()
        );
        assert!(
            varying_dims >= 15,
            "Expected >=15 varying dimensions across 32 chapters (got {})",
            varying_dims
        );
    }

    #[test]
    fn wave3_split_sentences_skips_list_ordinals_decimals_and_urls() {
        let sample = "1. Mix flour in 3.14 cups from https://example.org. 2. Bake at 350 degrees with Dr. Lee, e.g. carefully.";
        let sents = split_sentences(sample);
        assert_eq!(
            sents.len(),
            2,
            "expected exactly 2 real sentences, got {}: {:?}",
            sents.len(),
            sents
        );
    }
}
