"""
====================================================================
[Sleep-Time Continual Learning Pipeline Blueprint]
본 모듈은 experience_replay_gate.py 및 v5.1 코어 엔진과 결합하여
주간 추론 경험 수집(Daytime)과 유휴 시간 복습(Sleep Phase)을 연결하는 비동기 버퍼 매니저입니다.

[사용 예시 (Usage Example)]
    from CR_egregore_jax_test_v5_1_ventilation import execute_enterprise_training_step
    from experience_replay_gate import evaluate_experience_value
    from sleep_replay_buffer import SleepReplayBufferManager

    buffer_manager = SleepReplayBufferManager(target_seq_len=1024, spatial_dim=2048)

    # 1. 주간 추론 중 (Daytime): 게이트 통과 시 비동기 저장 ([B, T, D] 또는 [T, D] 모두 지원)
    should_save, surprise_score = evaluate_experience_value(log_metrics)
    if bool(should_save):
        buffer_manager.push_async(
            hidden_state=gemma_hidden_state,
            surprise_score=float(surprise_score),
            teacher_target=teacher_distilled_state  # MCP 반증 수집 또는 거대 모델 타겟이 있을 경우 전달
        )

    # 2. 유휴 시간 (Sleep Phase): Silicon MUX + XLA 정적 학습 루프 구동
    for (observer_batch, step_rng_key), target_batch in buffer_manager.yield_sleep_batches(batch_size=4):
        # v5.1의 execute_enterprise_training_step에 정적 배치([4, 1024, 2048]) 그대로 주입
        params, opt_state, total_loss, aux = execute_enterprise_training_step(
            params=params,
            opt_state=opt_state,
            observer_batch=(observer_batch, step_rng_key),
            optimizer=silicon_mux_optimizer,
            loss_fn_compiled=loss_fn_compiled
        )
====================================================================
"""


import os
import time
import glob
import json
import numpy as np
import jax
import jax.numpy as jnp
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, Tuple, Iterator, Optional

class SleepReplayBufferManager:
    """
    [KR] 추론 중 선별된 고가치 위상 경험(bfloat16)을 비동기로 디스크에 직렬화하고,
    수면 학습(Sleep Phase) 시 XLA 재컴파일 없는 고정 형상(Static Shape) 배치로 공급하는 매니저입니다.
    """
    def __init__(
        self,
        buffer_dir: str = "./egregore_sleep_buffer",
        max_capacity: int = 2048,
        target_seq_len: int = 1024,
        spatial_dim: int = 2048
    ):
        self.buffer_dir = buffer_dir
        self.max_capacity = max_capacity
        self.target_seq_len = target_seq_len
        self.spatial_dim = spatial_dim
        os.makedirs(self.buffer_dir, exist_ok=True)
        # 추론 루프 블로킹을 막기 위한 단일 비동기 I/O 워커
        self._io_executor = ThreadPoolExecutor(max_workers=1)

    @staticmethod
    def _jax_bf16_to_uint16(tensor: jax.Array) -> np.ndarray:
        """[KR] NumPy 직렬화 호환성을 위해 JAX bfloat16 텐서를 무손실 uint16 비트 배열로 재해석합니다."""
        bf16_tensor = jnp.astype(tensor, jnp.bfloat16)
        return np.asarray(jax.lax.bitcast_convert_type(bf16_tensor, jnp.uint16))

    @staticmethod
    def _uint16_to_jax_bf16(arr: np.ndarray) -> jax.Array:
        """[KR] 디스크에서 로드한 uint16 비트 배열을 원본 JAX bfloat16 텐서로 즉시 복원합니다."""
        u16_jax = jnp.asarray(arr, dtype=jnp.uint16)
        return jax.lax.bitcast_convert_type(u16_jax, jnp.bfloat16)


    def push_async(
        self,
        hidden_state: jax.Array,
        surprise_score: float,
        teacher_target: Optional[jax.Array] = None
    ):
        """
        [KR] 추론 스레드에서 호출: [B, T, D] 또는 [T, D] 텐서를 개별 시퀀스([T, D]) 단위로 안전하게 분리해 비동기 저장합니다.
        """
        score_val = float(surprise_score)
        
        # 2차원([T, D])이면 배치 차원(1)을 임시 부여해 일괄 처리
        if hidden_state.ndim == 2:
            hidden_state = jnp.expand_dims(hidden_state, axis=0)
            if teacher_target is not None and teacher_target.ndim == 2:
                teacher_target = jnp.expand_dims(teacher_target, axis=0)

        batch_len = hidden_state.shape[0]
        for idx in range(batch_len):
            state_u16 = self._jax_bf16_to_uint16(hidden_state[idx])
            target_u16 = self._jax_bf16_to_uint16(teacher_target[idx]) if teacher_target is not None else None
            timestamp_ns = time.time_ns() + idx  # 동일 나노초 파일명 덮어쓰기 방지

            self._io_executor.submit(
                self._write_to_disk, state_u16, target_u16, score_val, timestamp_ns
            )

    def _pad_or_truncate_sequence(self, seq_tensor: jax.Array) -> jax.Array:
        """
        [KR] XLA 정적 컴파일 궤적 유지를 위해 시퀀스 길이(T)를 고정 정렬합니다.
        (Zero-padding으로 인한 L2 Norm 붕괴를 막기 위해 구면 기저 스케일로 패딩)
        """
        curr_len = seq_tensor.shape[0]
        if curr_len == self.target_seq_len:
            return seq_tensor
        elif curr_len > self.target_seq_len:
            return seq_tensor[-self.target_seq_len :, :]
        else:
            pad_len = self.target_seq_len - curr_len
            sphere_fill = jnp.array(1.0 / jnp.sqrt(self.spatial_dim), dtype=seq_tensor.dtype)
            pad_block = jnp.full((pad_len, self.spatial_dim), fill_value=sphere_fill, dtype=seq_tensor.dtype)
            return jnp.concatenate([pad_block, seq_tensor], axis=0)

    def _write_to_disk(
        self,
        state_u16: np.ndarray,
        target_u16: Optional[np.ndarray],
        score: float,
        timestamp_ns: int
    ):
        self._enforce_capacity_limit()

        file_prefix = f"exp_{score:.4f}_{timestamp_ns}"
        npz_path = os.path.join(self.buffer_dir, f"{file_prefix}.npz")

        save_dict = {"hidden_state": state_u16, "score": np.array(score, dtype=np.float32)}
        if target_u16 is not None:
            save_dict["teacher_target"] = target_u16

        np.savez(npz_path, **save_dict)

    def _enforce_capacity_limit(self):
        files = glob.glob(os.path.join(self.buffer_dir, "exp_*.npz"))
        if len(files) >= self.max_capacity:
            files.sort()
            for old_file in files[: len(files) - self.max_capacity + 1]:
                try:
                    os.remove(old_file)
                except OSError:
                    pass


    def close(self):
        """[KR] 백그라운드 디스크 I/O 워커를 안전하게 종료합니다."""
        self._io_executor.shutdown(wait=True)



    def yield_sleep_batches(
        self,
        batch_size: int = 4,
        rng_key: Optional[jax.Array] = None,
        consume_after_load: bool = True
    ) -> Iterator[Tuple[Tuple[jax.Array, jax.Array], Optional[jax.Array]]]:
        """
        [KR] 유휴 시간(Sleep Phase) 학습 루프용 제너레이터.
        우선순위가 높은 경험부터 읽어 [Batch, Target_T, D] 정적 텐서와 PRNG 키 튜플을 반환합니다.
        """
        # 백그라운드 쓰기 작업 완료 대기
        self._io_executor.shutdown(wait=True)
        self._io_executor = ThreadPoolExecutor(max_workers=1)

        files = glob.glob(os.path.join(self.buffer_dir, "exp_*.npz"))
        # 점수 내림차순 정렬 (가장 학습 가치가 높은 경험부터 우선 학습)
        files.sort(reverse=True)

        # 배치 크기로 나누어떨어지는 정적 청크만 사용하여 XLA 재컴파일 원천 차단
        num_full_batches = len(files) // batch_size
        if num_full_batches == 0:
            return

        if rng_key is None:
            rng_key = jax.random.PRNGKey(int(time.time()))

        for b_idx in range(num_full_batches):
            batch_files = files[b_idx * batch_size : (b_idx + 1) * batch_size]
            state_list = []
            target_list = []
            has_targets = True

            for f_path in batch_files:
                with np.load(f_path) as data:
                    raw_state = self._uint16_to_jax_bf16(data["hidden_state"])
                    state_list.append(self._pad_or_truncate_sequence(raw_state))

                    if "teacher_target" in data:
                        raw_target = self._uint16_to_jax_bf16(data["teacher_target"])
                        target_list.append(self._pad_or_truncate_sequence(raw_target))
                    else:
                        has_targets = False

                # 학습에 소비된 경험은 디스크에서 제거하여 중복 과적합 방지
                if consume_after_load:
                    try:
                        os.remove(f_path)
                    except OSError:
                        pass

            # [B, T, D] 정적 배치 조립
            observer_batch = jnp.stack(state_list, axis=0)
            target_batch = jnp.stack(target_list, axis=0) if has_targets else None

            # v5.1 직교 위상 환기(Orthogonal Ventilation)용 스텝별 PRNG 키 분할
            rng_key, step_subkey = jax.random.split(rng_key)

            # create_pure_step_loss_function의 (observer_batch, step_rng_key) 규격에 정확히 맞춤
            yield (observer_batch, step_subkey), target_batch


def run_sleep_replay_buffer_unit_test():
    """[KR] bfloat16 비트 직렬화 무손실성, 정적 시퀀스 패딩, 우선순위 정렬 및 용량 제어를 검증합니다."""
    import shutil

    test_dir = "./_tmp_egregore_buffer_test"
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)

    print("=" * 88)
    print("[TEST] Egregore Sleep Replay Buffer Manager Verification")
    print("=" * 88)

    try:
        # 최대 용량 3개, 목표 시퀀스 길이 1024, 차원 2048로 매니저 초기화
        buffer = SleepReplayBufferManager(
            buffer_dir=test_dir,
            max_capacity=3,
            target_seq_len=1024,
            spatial_dim=2048
        )

        rng = jax.random.PRNGKey(2026)
        k1, k2, k3, k4 = jax.random.split(rng, 4)

        # 서로 다른 길이와 점수를 가진 4개 샘플 비동기 주입 (용량 3 초과 -> 최저점 0.30 폐기 예상)
        s_low = jax.random.normal(k1, (512, 2048), dtype=jnp.bfloat16)     # 점수 0.30 (폐기 대상)
        s_mid = jax.random.normal(k2, (512, 2048), dtype=jnp.bfloat16)     # 점수 0.60 (짧은 시퀀스 -> 구면 패딩)
        s_high = jax.random.normal(k3, (1500, 2048), dtype=jnp.bfloat16)   # 점수 0.95 (긴 시퀀스 -> 1024 절삭)
        s_batch = jax.random.normal(k4, (2, 1024, 2048), dtype=jnp.bfloat16) # 배치(2) 동시 입력 (점수 0.80)

        buffer.push_async(s_low, surprise_score=0.30)
        buffer.push_async(s_mid, surprise_score=0.60)
        buffer.push_async(s_high, surprise_score=0.95)
        buffer.push_async(s_batch, surprise_score=0.80)

        # 배치 크기 2로 수면 학습 배치 로드 (총 3개 파일 중 상위 2개만 1배치로 반환되어야 함)
        batches = list(buffer.yield_sleep_batches(batch_size=2, consume_after_load=True))
        assert len(batches) == 1, f"예상 배치 수(1) 불일치: {len(batches)}"

        (obs_batch, step_key), _ = batches[0]
        assert obs_batch.shape == (2, 1024, 2048), f"정적 배치 형상 불일치: {obs_batch.shape}"
        assert obs_batch.dtype == jnp.bfloat16, f"정밀도 불일치: {obs_batch.dtype}"

        # 1순위(0.95) 샘플의 뒷부분 1024 토큰이 비트 오차 0.0으로 복원되었는지 확인
        max_bit_diff = float(jnp.max(jnp.abs(
            jnp.astype(obs_batch[0], jnp.float32) - jnp.astype(s_high[-1024:], jnp.float32)
        )))
        assert max_bit_diff == 0.0, f"bfloat16 비트 직렬화 손실 발생: {max_bit_diff}"

        print(f"1. [정적 형상 정렬] 출력 배치 Shape: {obs_batch.shape}, Dtype: {obs_batch.dtype}")
        print(f"2. [무손실 비트 복원] bfloat16 <-> uint16 왕복 최대 오차: {max_bit_diff:.6f}")
        print(f"3. [우선순위 및 용량 제어] 5개 입력 -> 용량(3) 제한 및 상위 2개 배치 추출 성공")
        print("-" * 88)
        print("[PASS] SleepReplayBufferManager 단위 테스트를 완벽히 통과했습니다!")

    finally:
        buffer.close()
        if os.path.exists(test_dir):
            shutil.rmtree(test_dir)

if __name__ == "__main__":
    run_sleep_replay_buffer_unit_test()
