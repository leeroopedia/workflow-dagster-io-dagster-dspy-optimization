"""Dagster ConfigurableResource for DSPy model lifecycle management.

The DSPyResource centralizes LLM backend configuration (Gemini), and provides
save/load methods for persisting optimized DSPy models to disk.

Usage in Dagster definitions:
    dspy_resource = DSPyResource(
        models_directory="./models",
        gemini_api_key=EnvVar("GEMINI_API_KEY"),
        model_name="gemini-2.0-flash-exp",
    )
"""

import logging
from pathlib import Path

import dspy
from dagster import ConfigurableResource
from pydantic import Field

logger = logging.getLogger(__name__)


class DSPyResource(ConfigurableResource):
    """Dagster resource for configuring DSPy and managing model persistence.

    Attributes:
        models_directory: Directory to store serialized DSPy models.
        gemini_api_key: API key for the Gemini LLM backend.
        model_name: LLM model identifier (default: gemini-2.0-flash-exp).
        max_tokens: Maximum tokens per LLM call.
        temperature: Sampling temperature for the LLM.
    """

    models_directory: str = Field(description="Directory to store DSPy models")
    gemini_api_key: str = Field(description="Gemini API key for DSPy")
    model_name: str = Field(
        default="gemini-2.0-flash-exp", description="LM model for DSPy"
    )
    max_tokens: int = Field(default=8192, description="Max tokens for DSPy")
    temperature: float = Field(default=0.7, description="Temperature for DSPy")

    def configure_dspy(self) -> None:
        """Configure DSPy with the Gemini language model."""
        lm = dspy.LM(
            model=f"gemini/{self.model_name}",
            api_key=self.gemini_api_key,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        dspy.configure(lm=lm)
        logger.info("Configured DSPy with Gemini %s", self.model_name)

    def get_models_path(self) -> Path:
        """Return (and create if needed) the models storage directory."""
        models_path = Path(self.models_directory)
        models_path.mkdir(parents=True, exist_ok=True)
        return models_path

    def save_model(
        self, model: dspy.Module, model_name: str, version: str = "latest"
    ) -> Path:
        """Serialize a DSPy model to disk.

        Args:
            model: The DSPy module to save.
            model_name: Logical model name.
            version: Version tag (default: "latest").

        Returns:
            Path to the saved model file.
        """
        models_path = self.get_models_path()
        model_file = models_path / f"{model_name}_{version}.pkl"
        model.save(model_file, save_program=False)
        logger.info("Saved model to %s", model_file)
        return model_file

    def load_model(
        self, model: dspy.Module, model_name: str, version: str = "latest"
    ) -> dspy.Module:
        """Load a serialized DSPy model from disk.

        Args:
            model: An instantiated DSPy module to load weights into.
            model_name: Logical model name.
            version: Version tag (default: "latest").

        Returns:
            The loaded model.

        Raises:
            FileNotFoundError: If the model file does not exist.
        """
        models_path = self.get_models_path()
        model_file = models_path / f"{model_name}_{version}.pkl"

        if not model_file.exists():
            raise FileNotFoundError(f"Model not found: {model_file}")

        model.load(model_file)
        logger.info("Loaded model from %s", model_file)
        return model
