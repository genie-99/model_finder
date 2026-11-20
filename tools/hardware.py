from __future__ import annotations

import csv
import io
import math
import platform
import subprocess
from typing import Literal

from langchain_core.tools import ToolException, tool

try:
    import psutil
except ImportError:
    psutil = None

from ..schemas import Hardware


_BYTES_PER_GIB = 2**30


def _memory_pair(
    total,
    available,
    divisor: int,
) -> tuple[float, float]:
    """메모리 값을 검증하고 GiB 단위로 변환한다."""
    total = float(total)
    available = float(available)

    if (
        not math.isfinite(total)
        or not math.isfinite(available)
        or not 0 <= available <= total
    ):
        raise ValueError(
            "메모리는 유한한 숫자이며 "
            "0 <= available <= installed여야 합니다."
        )

    return total / divisor, available / divisor


def _system_memory(
    architecture: Literal["system", "unified"],
) -> Hardware:
    """시스템 메모리를 조회한다."""
    if psutil is None:
        raise ToolException(
            "시스템 메모리 조회에 psutil 설치가 필요합니다."
        )

    try:
        memory = psutil.virtual_memory()

        total, available = _memory_pair(
            memory.total,
            memory.available,
            _BYTES_PER_GIB,
        )

        return Hardware(
            memory_architecture=architecture,
            source="runtime_host",
            installed_memory=total,
            available_memory=available,
        )

    except Exception as exc:
        raise ToolException(
            f"시스템 메모리 조회 실패: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _nvidia_memory(gpu_index: int) -> Hardware:
    """지정한 NVIDIA GPU 한 장의 메모리를 조회한다."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(gpu_index),
                "--query-gpu=memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
            shell=False,
        )

        rows = [
            row
            for row in csv.reader(io.StringIO(result.stdout))
            if row and any(cell.strip() for cell in row)
        ]

        if len(rows) != 1 or len(rows[0]) != 2:
            raise ValueError(
                "선택한 GPU 한 장의 total, free 두 값이 필요합니다."
            )

        # nvidia-smi의 MiB 값을 GiB로 변환한다.
        total, available = _memory_pair(
            rows[0][0],
            rows[0][1],
            1024,
        )

        return Hardware(
            memory_architecture="dedicated",
            source="runtime_host",
            installed_memory=total,
            available_memory=available,
        )

    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        csv.Error,
    ) as exc:
        raise ToolException(
            f"NVIDIA GPU {gpu_index} 메모리 조회 실패: "
            f"{type(exc).__name__}: {str(exc)[:200]}"
        ) from exc


@tool
def inspect_hardware(
    target: Literal["auto", "system", "nvidia"] = "auto",
    gpu_index: int = 0,
) -> dict:
    """현재 Python 실행 호스트의 메모리 풀 하나를 조회한다.

    Args:
        target: auto, system, nvidia 중 조회 방식.
        gpu_index: 조회할 NVIDIA GPU 번호.

    Returns:
        hardware, observed_on, device, warnings.
        메모리 단위는 GiB.
    """
    if gpu_index < 0:
        raise ToolException(
            "gpu_index는 0 이상의 정수여야 합니다."
        )

    warnings = [
        (
            "Python 실행 호스트의 관측값입니다. "
            "원격 사용자의 PC 정보로 간주하지 마세요."
        ),
        (
            "가용 메모리는 조회 시점의 값이며 "
            "예약 용량이나 실제 추론 가능성을 보장하지 않습니다."
        ),
    ]

    is_apple_silicon = (
        platform.system() == "Darwin"
        and platform.machine().lower() in {"arm64", "aarch64"}
    )

    if target == "auto" and is_apple_silicon:
        hardware = _system_memory("unified")
        device = "Apple silicon 공유 시스템 메모리"

        warnings.append(
            "운영체제와 공유하는 시스템 메모리이며 "
            "GPU의 보장된 가용 예산이 아닙니다."
        )

    else:
        hardware = None

        if target in {"auto", "nvidia"}:
            try:
                hardware = _nvidia_memory(gpu_index)
                device = f"nvidia-smi GPU index {gpu_index}"

                warnings.append(
                    "선택한 GPU 한 장만 조회했습니다. "
                    "다른 GPU나 시스템 메모리를 합산하지 않습니다."
                )
                warnings.append(
                    "nvidia-smi 장치 번호와 추론 런타임의 "
                    "장치 가시성·호환성은 별도 확인이 필요합니다."
                )

            except ToolException as exc:
                if target == "nvidia":
                    raise

                warnings.append(
                    f"{exc}. GPU 부재를 뜻하지 않으며 "
                    "시스템 메모리로 대체합니다."
                )

        if hardware is None:
            hardware = _system_memory("system")
            device = "시스템 메모리"

    return {
        "hardware": hardware.model_dump(mode="json"),
        "observed_on": "runtime_host",
        "device": device,
        "warnings": warnings,
    }


@tool
def estimate_runtime_fit(
    parameter_count: int | None = None,
    hardware: Hardware | None = None,
    bits_per_parameter: Literal[4, 8, 16, 32] = 16,
    deployment_mode: Literal[
        "self_hosted",
        "managed_api",
        "either",
    ] | None = None,
) -> dict:
    """가중치 저장에 필요한 메모리의 이론적 하한을 계산한다.

    실제 모델을 다운로드하거나 실행하지 않는다.
    추가 실행 메모리와 장치 호환성은 검증하지 않는다.
    """
    if parameter_count is not None and parameter_count <= 0:
        raise ToolException(
            "parameter_count는 전체 저장 파라미터 수인 "
            "양의 정수 또는 None이어야 합니다."
        )

    assumptions = [
        (
            f"전체 저장 파라미터마다 {bits_per_parameter}비트를 가정합니다. "
            "활성 파라미터 수만 사용하면 안 됩니다."
        ),
        (
            "가중치 저장량의 이론적 하한이며 KV 캐시(Key-Value cache), "
            "활성값, 임시 버퍼, 런타임 메모리를 제외합니다."
        ),
        (
            "양자화 메타데이터·정렬 여유를 제외하며 실제 정밀도, "
            "양자화 지원, 커널·장치 호환성은 미검증입니다."
        ),
        (
            "한 메모리 풀만 비교합니다. 여러 GPU 합산, CPU 오프로딩, "
            "공유 메모리의 GPU 예산은 검증하지 않습니다."
        ),
    ]

    result = {
        "status": "unknown",
        "weights_memory_gib": None,
        "available_memory_gib": None,
        "assumptions": assumptions,
        "reason": "",
    }

    if deployment_mode == "managed_api":
        result.update(
            status="not_applicable",
            reason=(
                "관리형 API는 이 로컬 메모리 비교가 적용되지 않습니다. "
                "실제 제공 서비스·접근권한·호출 성공은 미검증입니다."
            ),
        )
        return result

    if deployment_mode != "self_hosted":
        result["reason"] = (
            "직접 실행(self_hosted)으로 확정되지 않아 "
            "로컬 메모리 부족을 판정하지 않습니다."
        )
        return result

    if hardware is not None:
        total = hardware.installed_memory
        available = hardware.available_memory

        invalid_memory = any(
            value is not None
            and (
                not math.isfinite(value)
                or value < 0
            )
            for value in (total, available)
        )

        if invalid_memory:
            raise ToolException(
                "메모리는 유한한 0 이상의 GiB 값이어야 합니다."
            )

        if (
            total is not None
            and available is not None
            and available > total
        ):
            raise ToolException(
                "available_memory가 installed_memory보다 클 수 없습니다."
            )

        result["available_memory_gib"] = available

    if parameter_count is None:
        result["reason"] = (
            "전체 파라미터 수가 없어 가중치 메모리를 추정할 수 없습니다."
        )
        return result

    try:
        weight_memory = (
            parameter_count
            * bits_per_parameter
            / (8 * _BYTES_PER_GIB)
        )
    except OverflowError as exc:
        raise ToolException(
            "parameter_count가 계산 가능한 숫자 범위를 초과했습니다."
        ) from exc

    result["weights_memory_gib"] = weight_memory

    available = result["available_memory_gib"]

    if available is None:
        result["reason"] = (
            "가용 메모리가 미확인이므로 비교할 수 없습니다. "
            "설치 용량으로 대체하지 않습니다."
        )

    elif weight_memory > available:
        result.update(
            status="insufficient",
            reason=(
                "지정한 저장 비트 수와 단일 메모리 풀 가정에서 "
                "가중치만으로 가용량을 초과합니다. "
                "다른 정밀도·오프로딩 가능성은 미검증입니다."
            ),
        )

    else:
        result["reason"] = (
            "가중치 하한이 가용량 이하여도 나머지 추론 메모리와 "
            "호환성이 미확인이므로 실행 가능을 보장할 수 없습니다."
        )

    return result
