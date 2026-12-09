from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """Setting read from the.env file."""

    whisper_model : str = "base"
    max_audio_seconds : int = 600

    model_config = SettingsConfigDict(env_file = ".env", extra = "ignore")

settings = Settings()