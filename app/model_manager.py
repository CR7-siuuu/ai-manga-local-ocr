"""Pinned Apache-2.0 assets. No Hub code execution, global cache or network on cache hits."""

import hashlib
import logging
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock
from urllib.request import urlopen

from app.config import Precision, Settings

log = logging.getLogger(__name__)
RAPID = "SWHL/RapidOCR/resolve/1cfba2e90fc938db55889873735088de210cc173"
MOBILE = "ml-resources/RapidOCR/resolve/9e3e86b140e395f7cc8fd546e809def4c7a45ff4"
MANGA = "onnx-community/manga-ocr-base-ONNX/resolve/f9023406bb2f6b17df67bc4a327c56ecd20611f0"
TOKENS = "kha-white/manga-ocr-base/resolve/aa6573bd10b0d446cbf622e29c3e084914df9741"
VIETNAMESE = (
    "dekthedev/PP-OCRv5-mobile-rec-vi-synth-RK3588/resolve/"
    "6bf8e49a3e20eefc3b1f719b49038d22cba57706"
)


@dataclass(frozen=True)
class Asset:
    source: str
    size: int
    sha256: str

    @property
    def name(self):
        return self.source.rsplit("/", 1)[1]


# SHA-256 from the pinned LFS objects, or the raw bytes for small Git files.
COMMON = {
    "detector": Asset(
        f"{RAPID}/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
        4745517,
        "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
    ),
    "zh-CN": Asset(
        f"{RAPID}/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
        10857958,
        "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b",
    ),
    "en": Asset(
        f"{MOBILE}/onnx/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile.onnx",
        7653044,
        "e8770c967605983d1570cdf5352041dfb68fa0c21664f49f47b155abd3e0e318",
    ),
    "ko": Asset(
        f"{MOBILE}/onnx/PP-OCRv4/rec/korean_PP-OCRv4_rec_mobile.onnx",
        24067780,
        "ab151ba9065eccd98f884cf4d927db091be86137276392072edd4f9d43ad7426",
    ),
    # The broader v5 dictionary also covers traditional Chinese and kana for auto.
    "zh-TW": Asset(
        f"{MOBILE}/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx",
        16631306,
        "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5",
    ),
    # Six Latin-script sources share one dictionary and one runtime session.
    "latin": Asset(
        f"{MOBILE}/onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx",
        7904513,
        "b20bd37c168a570f583afbc8cd7925603890efbcdc000a59e22c269d160b5f5a",
    ),
    "ru": Asset(
        f"{MOBILE}/onnx/PP-OCRv5/rec/eslav_PP-OCRv5_rec_mobile.onnx",
        7911802,
        "08705d6721849b1347d26187f15a5e362c431963a2a62bfff4feac578c489aab",
    ),
    "ar": Asset(
        f"{MOBILE}/onnx/PP-OCRv4/rec/arabic_PP-OCRv4_rec_mobile.onnx",
        7685206,
        "4a9011bef71687bb84288dc86ad2471bd5d37b717ddf672dd156f9e7a5601bac",
    ),
    "th": Asset(
        f"{MOBILE}/onnx/PP-OCRv5/rec/th_PP-OCRv5_rec_mobile.onnx",
        7915294,
        "de541dd83161c241ff426f7ecfd602a0ba77d686cf3ab9a6c255ea82fd08006e",
    ),
    # The stock Latin alphabet omits Vietnamese tone combinations.
    "vi": Asset(
        f"{VIETNAMESE}/ppocrv5_vi_rec.onnx",
        8068048,
        "7b024adc9b764447ed81704bf845c84ceb493bdf69b2f0053af2d29c184b84a3",
    ),
    "vi_dict": Asset(
        f"{VIETNAMESE}/vi_dict.txt",
        2976,
        "0081e7f08724242c40ca7be750260c158c2431a120db5f7e1bdff8a5afaba76d",
    ),
    "vocab": Asset(
        f"{TOKENS}/vocab.txt",
        24072,
        "344fbb6b8bf18c57839e924e2c9365434697e0227fac00b88bb4899b78aa594d",
    ),
    "tokens": Asset(
        f"{TOKENS}/special_tokens_map.json",
        112,
        "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    ),
}
JAPANESE = {
    "int8": {
        "encoder": Asset(
            f"{MANGA}/onnx/encoder_model_int8.onnx",
            86967767,
            "ddd1af56963093795705fa38da6ce7e6567d1658e7c7359db7e13fcd37dbf279",
        ),
        "decoder": Asset(
            f"{MANGA}/onnx/decoder_model_int8.onnx",
            29627936,
            "2e7177d2b0a59f1c612b694ed70c13971bee765cc2b2bc7bc9376e4753652f27",
        ),
    },
    "fp32": {
        "encoder": Asset(
            f"{MANGA}/onnx/encoder_model.onnx",
            343377067,
            "df35f64c2400ea860c70a2d06f2a1f99892374a78c89fcf35308076557a3863f",
        ),
        "decoder": Asset(
            f"{MANGA}/onnx/decoder_model.onnx",
            117445718,
            "31ca14d6dee6b3966144e128d0481d5a91f5083cbced81fe7a9571713fa50cd4",
        ),
    },
}


def manifest(precision: Precision) -> dict[str, Asset]:
    return COMMON | JAPANESE[precision]


class DownloadCancelled(Exception):
    """The server is shutting down or switching devices."""


class ModelManager:
    def __init__(self, settings: Settings):
        self.directory = settings.models_dir
        self.assets = manifest(settings.manga_ocr_precision)
        self.paths = {key: self.directory / a.name for key, a in self.assets.items()}
        self.total = sum(a.size for a in self.assets.values())
        self.progress = 0.0
        self.ready = False
        self._lock = Lock()
        self.cancelled = Event()

    def ensure(self) -> dict[str, Path]:
        with self._lock:
            if self.ready:
                return self.paths
            self.directory.mkdir(parents=True, exist_ok=True)
            completed = 0
            for key, asset in self.assets.items():
                if self.cancelled.is_set():
                    raise DownloadCancelled
                path = self.paths[key]
                if not self._valid(path, asset):
                    log.info("Downloading %s (%d bytes)", asset.name, asset.size)
                    for attempt in range(3):
                        try:
                            self._download(path, asset, completed)
                            break
                        except (OSError, HTTPException) as exc:
                            if attempt == 2:
                                raise
                            log.warning("Retrying %s: %s", asset.name, exc)
                            if self.cancelled.wait(2**attempt):
                                raise DownloadCancelled from exc
                completed += asset.size
                self.progress = completed / self.total
            self.ready = True
            return self.paths

    @staticmethod
    def _valid(path: Path, asset: Asset) -> bool:
        if not path.is_file() or path.stat().st_size != asset.size:
            return False
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == asset.sha256

    def _download(self, path: Path, asset: Asset, completed: int):
        digest = hashlib.sha256()
        size = 0
        with NamedTemporaryFile(dir=self.directory, suffix=".part", delete=False) as out:
            temp = Path(out.name)
        try:
            with (
                urlopen(f"https://huggingface.co/{asset.source}", timeout=60) as src,
                temp.open("wb") as f,
            ):
                while chunk := src.read(512 * 1024):
                    if self.cancelled.is_set():
                        raise DownloadCancelled
                    size += len(chunk)
                    if size > asset.size:
                        raise OSError(f"Oversized download: {asset.name}")
                    digest.update(chunk)
                    f.write(chunk)
                    self.progress = min(0.9999, (completed + size) / self.total)
            if size != asset.size or digest.hexdigest() != asset.sha256:
                raise OSError(f"Integrity check failed: {asset.name} ({size} bytes)")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
