"""Wire format shared by the companion, tests and benchmark."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app import __version__

Direction = Literal["auto", "rtl", "ltr"]
Orientation = Literal["vertical", "horizontal"]
Language = Literal["auto", "ja", "en", "zh-CN", "zh-TW", "ko", "zh"]
Coordinate = Annotated[int, Field(strict=True, ge=0, le=1000)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Color = Annotated[str, Field(pattern="^#[0-9a-f]{6}$")]


class Health(BaseModel):
    status: Literal["ok", "error"] = "ok"
    version: str = __version__
    device: Literal["cpu", "directml"]
    available_providers: list[str]
    engines: dict[str, str]
    models_ready: bool
    download_progress: Fraction
    supported_langs: list[str] = ["auto", "ja", "en", "zh-CN", "zh-TW", "ko"]


class OCRRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    image_base64: str = Field(min_length=1, max_length=32 * 1024 * 1024)
    source_lang: Language = "ja"
    reading_direction: Direction = "auto"
    merge_boxes: bool = True
    skip_sfx: bool = True
    include_bg_info: bool = True
    include_bg_patch: bool = True


class Block(BaseModel):
    id: int = Field(ge=0)
    box_2d: list[Coordinate] = Field(min_length=4, max_length=4)
    text: str
    detected_lang: str
    confidence: Fraction
    orientation: Orientation
    reading_order: int = Field(ge=0)
    is_sfx_candidate: bool
    bg_type: Literal["solid", "complex"] | None = None
    bg_color: Color | None = None
    text_color: Literal["#000000", "#ffffff"] | None = None
    bg_patch_base64: str | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        y1, x1, y2, x2 = self.box_2d
        if y1 >= y2 or x1 >= x2:
            raise ValueError("Empty or inverted box")
        if self.bg_patch_base64 is not None and (
            self.bg_type != "complex"
            or not self.bg_patch_base64.startswith("data:image/webp;base64,")
        ):
            raise ValueError("Only complex backgrounds can have WebP patches")
        return self


class OCRResponse(BaseModel):
    blocks: list[Block]
    elapsed_ms: int = Field(ge=0)


class LLMModelsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    base_url: str
    api_key: str | None = Field(default=None, repr=False, pattern=r"^[\x20-\x7e]*$")


class LLMChatRequest(LLMModelsRequest):
    payload: dict = Field(repr=False)


class LLMPullRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model: str = Field(min_length=1, max_length=128)
    base_url: str = "http://127.0.0.1:11434/v1"
