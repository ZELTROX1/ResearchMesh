"""
Configuration management for the Literature Review Generator.

This module handles loading and validation of configuration parameters from YAML files,
environment variables, and provides runtime configuration access throughout the system.
"""

import os
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union
from dataclasses import dataclass, field

import yaml
from pydantic import BaseModel, Field, field_validator


logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for ML models."""
    spacy_model: str = "en_core_web_sm"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    enable_gpu: bool = False
    batch_size: int = 32
    max_sequence_length: int = 512


@dataclass
class TopicModelingConfig:
    """Configuration for topic modeling."""
    min_topics: int = 3
    max_topics: int = 10
    lda_alpha: float = 0.1
    lda_beta: float = 0.01
    bertopic_min_cluster_size: int = 5
    coherence_threshold: float = 0.4


@dataclass
class SimilarityConfig:
    """Configuration for similarity calculations."""
    statistical_threshold: float = 0.7
    semantic_threshold: float = 0.8
    highly_related_threshold: float = 0.8
    min_cluster_size: int = 2


@dataclass
class LLMConfig:
    """Configuration for LLM integration."""
    provider: str = "groq"
    model_name: str = "mixtral-8x7b-32768"
    api_key: Optional[str] = None
    temperature: float = 0.3
    max_tokens: int = 4000
    timeout: int = 60
    max_retries: int = 3
    base_delay: float = 1.0


@dataclass
class CacheConfig:
    """Configuration for caching."""
    enabled: bool = True
    redis_url: str = "redis://localhost:6379/0"
    ttl_seconds: int = 86400  # 24 hours
    max_memory: str = "1gb"


@dataclass
class APIConfig:
    """Configuration for API server."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    rate_limit_per_minute: int = 10
    max_corpus_size: int = 100
    async_threshold: int = 20


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: Optional[str] = None
    max_file_size: int = 100 * 1024 * 1024  # 100MB
    backup_count: int = 5
    console_output: bool = True


@dataclass
class PerformanceConfig:
    """Configuration for performance optimization."""
    max_workers: int = 4
    memory_limit_gb: float = 4.0
    enable_parallel_processing: bool = True
    batch_processing_threshold: int = 50


@dataclass
class QualityConfig:
    """Configuration for quality thresholds."""
    min_citation_coverage: float = 0.8
    min_coherence_score: float = 0.6
    min_word_count: int = 1000
    max_word_count: int = 3000
    rouge_threshold: float = 0.3


@dataclass
class SystemConfig:
    """Complete system configuration."""
    models: ModelConfig = field(default_factory=ModelConfig)
    topic_modeling: TopicModelingConfig = field(default_factory=TopicModelingConfig)
    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    api: APIConfig = field(default_factory=APIConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    
    def validate(self) -> None:
        """Validate configuration parameters."""
        errors = []
        
        # Validate topic modeling
        if self.topic_modeling.min_topics >= self.topic_modeling.max_topics:
            errors.append("min_topics must be less than max_topics")
        
        # Validate similarity thresholds
        if not (0.0 <= self.similarity.statistical_threshold <= 1.0):
            errors.append("statistical_threshold must be between 0 and 1")
        
        # Validate LLM config
        if self.llm.temperature < 0.0 or self.llm.temperature > 2.0:
            errors.append("LLM temperature must be between 0 and 2")
        
        # Validate quality thresholds
        if not (0.0 <= self.quality.min_citation_coverage <= 1.0):
            errors.append("min_citation_coverage must be between 0 and 1")
        
        if self.quality.min_word_count >= self.quality.max_word_count:
            errors.append("min_word_count must be less than max_word_count")
        
        if errors:
            raise ValueError(f"Configuration validation failed: {'; '.join(errors)}")


class ConfigManager:
    """Manages configuration loading and validation."""
    
    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        """Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file. If None, uses default locations.
        """
        self.config_path = config_path
        self._config: Optional[SystemConfig] = None
    
    def load_config(self) -> SystemConfig:
        """Load configuration from file and environment variables.
        
        Returns:
            Validated system configuration.
            
        Raises:
            ValueError: If configuration validation fails.
            FileNotFoundError: If configuration file not found.
        """
        if self._config is not None:
            return self._config
        
        # Load from file
        config_data = self._load_from_file()
        
        # Override with environment variables
        config_data = self._override_with_env(config_data)
        
        # Create configuration object
        self._config = self._create_config(config_data)
        
        # Validate configuration
        self._config.validate()
        
        logger.info("Configuration loaded and validated successfully")
        return self._config
    
    def _load_from_file(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        config_paths = self._get_config_paths()
        
        for path in config_paths:
            if path.exists():
                logger.info(f"Loading configuration from {path}")
                with open(path, 'r') as f:
                    return yaml.safe_load(f) or {}
        
        logger.warning("No configuration file found, using defaults")
        return {}
    
    def _get_config_paths(self) -> list[Path]:
        """Get list of potential configuration file paths."""
        if self.config_path:
            return [Path(self.config_path)]
        
        return [
            Path("config.yaml"),
            Path("config.yml"),
            Path("literature_review_generator.yaml"),
            Path("literature_review_generator.yml"),
            Path.home() / ".literature_review_generator" / "config.yaml",
            Path("/etc/literature_review_generator/config.yaml"),
        ]
    
    def _override_with_env(self, config_data: Dict[str, Any]) -> Dict[str, Any]:
        """Override configuration with environment variables."""
        env_mappings = {
            "LRG_GROQ_API_KEY": ("llm", "api_key"),
            "LRG_REDIS_URL": ("cache", "redis_url"),
            "LRG_LOG_LEVEL": ("logging", "level"),
            "LRG_API_HOST": ("api", "host"),
            "LRG_API_PORT": ("api", "port"),
            "LRG_ENABLE_GPU": ("models", "enable_gpu"),
            "LRG_MAX_WORKERS": ("performance", "max_workers"),
        }
        
        for env_var, (section, key) in env_mappings.items():
            value = os.getenv(env_var)
            if value is not None:
                if section not in config_data:
                    config_data[section] = {}
                
                # Type conversion
                if key in ["port", "max_workers"]:
                    value = int(value)
                elif key in ["enable_gpu"]:
                    value = value.lower() in ("true", "1", "yes", "on")
                
                config_data[section][key] = value
                logger.info(f"Override {section}.{key} from environment variable {env_var}")
        
        return config_data
    
    def _create_config(self, config_data: Dict[str, Any]) -> SystemConfig:
        """Create SystemConfig object from configuration data."""
        config = SystemConfig()
        
        # Update each section
        for section_name, section_data in config_data.items():
            if hasattr(config, section_name) and isinstance(section_data, dict):
                section_obj = getattr(config, section_name)
                for key, value in section_data.items():
                    if hasattr(section_obj, key):
                        setattr(section_obj, key, value)
                    else:
                        logger.warning(f"Unknown configuration key: {section_name}.{key}")
        
        return config
    
    def get_config(self) -> SystemConfig:
        """Get current configuration, loading if necessary."""
        if self._config is None:
            return self.load_config()
        return self._config
    
    def reload_config(self) -> SystemConfig:
        """Reload configuration from file."""
        self._config = None
        return self.load_config()


# Global configuration manager instance
_config_manager: Optional[ConfigManager] = None


def get_config_manager() -> ConfigManager:
    """Get global configuration manager instance."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager


def get_config() -> SystemConfig:
    """Get current system configuration."""
    return get_config_manager().get_config()


def setup_logging(config: Optional[LoggingConfig] = None) -> None:
    """Setup logging configuration.
    
    Args:
        config: Logging configuration. If None, uses system config.
    """
    if config is None:
        config = get_config().logging
    
    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, config.level.upper()),
        format=config.format,
        force=True
    )
    
    # Add file handler if specified
    if config.file_path:
        from logging.handlers import RotatingFileHandler
        
        log_path = Path(config.file_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=config.max_file_size,
            backupCount=config.backup_count
        )
        file_handler.setFormatter(logging.Formatter(config.format))
        
        root_logger = logging.getLogger()
        root_logger.addHandler(file_handler)
    
    # Disable console output if specified
    if not config.console_output:
        root_logger.handlers = [h for h in root_logger.handlers 
                               if not isinstance(h, logging.StreamHandler)]
    
    logger.info("Logging configuration applied")


# Configuration validation schemas using Pydantic
class ConfigValidationSchema(BaseModel):
    """Pydantic schema for configuration validation."""
    
    class ModelConfigSchema(BaseModel):
        spacy_model: str = "en_core_web_sm"
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
        enable_gpu: bool = False
        batch_size: int = Field(ge=1, le=1000)
        max_sequence_length: int = Field(ge=128, le=2048)
    
    class TopicModelingConfigSchema(BaseModel):
        min_topics: int = Field(ge=2, le=50)
        max_topics: int = Field(ge=3, le=100)
        lda_alpha: float = Field(gt=0.0, le=1.0)
        lda_beta: float = Field(gt=0.0, le=1.0)
        bertopic_min_cluster_size: int = Field(ge=2, le=100)
        coherence_threshold: float = Field(ge=0.0, le=1.0)
        
        @field_validator('max_topics')
        @classmethod
        def max_topics_greater_than_min(cls, v, info):
            if 'min_topics' in info.data and v <= info.data['min_topics']:
                raise ValueError('max_topics must be greater than min_topics')
            return v
    
    class LLMConfigSchema(BaseModel):
        provider: str = Field(pattern="^(groq|openai|local)$")
        model_name: str
        api_key: Optional[str] = None
        temperature: float = Field(ge=0.0, le=2.0)
        max_tokens: int = Field(ge=100, le=32000)
        timeout: int = Field(ge=10, le=300)
        max_retries: int = Field(ge=1, le=10)
        base_delay: float = Field(ge=0.1, le=10.0)
    
    models: ModelConfigSchema = ModelConfigSchema(
        batch_size=32,
        max_sequence_length=512
    )
    topic_modeling: TopicModelingConfigSchema = TopicModelingConfigSchema(
        min_topics=3,
        max_topics=10,
        lda_alpha=0.1,
        lda_beta=0.01,
        bertopic_min_cluster_size=5,
        coherence_threshold=0.4
    )
    llm: LLMConfigSchema = LLMConfigSchema(
        provider="groq",
        model_name="mixtral-8x7b-32768",
        temperature=0.3,
        max_tokens=4000,
        timeout=60,
        max_retries=3,
        base_delay=1.0
    )


def validate_config_with_pydantic(config_data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate configuration data using Pydantic schemas.
    
    Args:
        config_data: Raw configuration data.
        
    Returns:
        Validated configuration data.
        
    Raises:
        ValueError: If validation fails.
    """
    try:
        # Validate only the sections we have schemas for
        validated_sections = {}
        
        for section in ['models', 'topic_modeling', 'llm']:
            if section in config_data:
                schema_class = getattr(ConfigValidationSchema, f"{section.title().replace('_', '')}ConfigSchema")
                validated_sections[section] = schema_class(**config_data[section]).dict()
        
        # Merge with original data
        result = config_data.copy()
        result.update(validated_sections)
        
        return result
        
    except Exception as e:
        raise ValueError(f"Configuration validation failed: {e}")
