use thiserror::Error;

#[derive(Debug, Error)]
pub enum HaroError {
    #[error("storage error: {0}")]
    Storage(#[from] rusqlite::Error),

    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("llm backend error: {0}")]
    Backend(String),

    #[error("invalid response from model: {0}")]
    ModelParse(String),

    #[error("memory not found: {0}")]
    NotFound(String),

    #[error("invalid configuration: {0}")]
    Config(String),
}

pub type Result<T> = std::result::Result<T, HaroError>;
