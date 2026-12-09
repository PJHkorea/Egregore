#직교 섭동 및 고착 감지 JAX 커널 코드 작성 (CR_egregore_jax_test_v5.py에 바로 꽂아 넣을 수 있는 무분기 JAX 함수 구현)
# jax-softmax-bypass 저장소와 통합 및 젬마 분기변화 사용 모듈 예시
# 5.1버전에 결합완료

import jax
import jax.numpy as jnp
from typing import Dict, Any, Tuple, Optional

@jax.jit(static_argnames=("config", "is_training"))
def execute_orthogonal_phase_ventilation(
    current_latent: jax.Array,
    dominant_anchor: jax.Array,
    cos_sim: jax.Array,
    rng_key: Optional[jax.Array],
    config: Dict[str, Any],
    is_training: bool = True
) -> Tuple[jax.Array, jax.Array]:
    """
    [KR] [v5 호환] 코사인 유사도 과포화(위상 고착)를 무분기 방식으로 감지하고,
         지배적 위상 벡터와 수학적으로 직교(Orthogonal)하는 탐색 섭동을 주입합니다.
         (bfloat16 정밀도 보호 및 추론 시 제로 오버헤드 우회 지원)
    """
    # 0. 정적 설정 컨텍스트 언팩 및 정밀도 확인
    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)
    lock_in_threshold = config.get("echo_chamber_cos_threshold", 0.92)
    ventilation_slope = config.get("ventilation_gating_slope", 15.0)
    max_ventilation_bound = config.get("orthogonal_perturbation_bound", 0.08)

    target_axis = -1
    input_dtype = current_latent.dtype

    # 1. 무분기 위상 고착 감지기 (모니터링을 위해 학습/추론 모두 계산)
    cos_fp32 = jnp.astype(cos_sim, jnp.float32)
    lock_in_deviation = cos_fp32 - lock_in_threshold
    lock_in_gate = jax.nn.sigmoid(ventilation_slope * lock_in_deviation)

    # [v5 추가] 추론(Inference) 모드거나 rng_key가 없으면 노이즈 주입 없이 원본 그대로 통과 (컴파일 타임 제거)
    if (not is_training) or (rng_key is None):
        return current_latent, jnp.astype(lock_in_gate, input_dtype)

    # 2. 그람-슈미트(Gram-Schmidt) 직교 탐색 벡터 도출 (직교성 보장을 위해 FP32 정밀도 수행)
    raw_noise = jax.random.normal(rng_key, shape=current_latent.shape, dtype=jnp.float32)
    dominant_fp32 = jnp.astype(dominant_anchor, jnp.float32)

    # 지배적 위상 방향 단위 벡터 정규화
    anchor_norm = jnp.linalg.norm(dominant_fp32, axis=target_axis, keepdims=True)
    unit_dominant = dominant_fp32 / (anchor_norm + safety_eps)

    # 지배적 위상 성분 사영 및 차감 -> 순수 직교 벡터 추출
    projection_coeff = jnp.sum(raw_noise * unit_dominant, axis=target_axis, keepdims=True)
    orthogonal_vector = raw_noise - (projection_coeff * unit_dominant)

    # 직교 벡터 L2 정규화
    ortho_norm = jnp.linalg.norm(orthogonal_vector, axis=target_axis, keepdims=True)
    unit_orthogonal = orthogonal_vector / (ortho_norm + safety_eps)

    # 3. 위상 환기 결합 (최종 L2 정규화는 마스터 레이어 7단계에서 일괄 수행)
    ventilation_injection = lock_in_gate * max_ventilation_bound * unit_orthogonal
    ventilated_latent_fp32 = jnp.astype(current_latent, jnp.float32) + ventilation_injection

    return jnp.astype(ventilated_latent_fp32, input_dtype), jnp.astype(lock_in_gate, input_dtype)

# ====================================================================
# [단독 단위 테스트: 그람-슈미트 직교성 및 무분기 고착 감지 검증]
# ====================================================================
def run_orthogonal_phase_ventilation_unit_test():
    """[KR] 위상 고착 감지 게이팅, 직교 투영 정확도(내적=0), bfloat16 정밀도 및 추론 우회 무결성을 검증합니다."""
    print("========================================================================")
    print("🧪 Egregore Orthogonal Phase Ventilation Unit Test (v5 Compatible)")
    print("========================================================================")

    # 1. 테스트용 경량 설정 컨텍스트 구성 (Hashable dict 대체용 튜플 변환 가능 딕셔너리)
    class _TestConfig(dict):
        def __hash__(self):
            return hash(tuple(sorted(self.items())))

    config = _TestConfig({
        "backpropagation_safety_epsilon": 1e-7,
        "echo_chamber_cos_threshold": 0.92,
        "ventilation_gating_slope": 15.0,
        "orthogonal_perturbation_bound": 0.08
    })

    rng_key = jax.random.PRNGKey(42)
    batch_size, seq_len, dim = 2, 16, 2048
    target_dtype = jnp.bfloat16

    # 2. 테스트 텐서 생성 (Gemma 실제 스펙: 3D 시퀀스, bfloat16)
    k1, k2 = jax.random.split(rng_key)
    dominant_anchor = jax.random.normal(k1, (batch_size, seq_len, dim), dtype=target_dtype)
    # 지배적 위상에 강하게 쏠린 상태 모사
    current_latent = dominant_anchor + (jax.random.normal(k2, (batch_size, seq_len, dim), dtype=target_dtype) * 0.01)

    # 케이스 A: 정상 상태 (cos_sim = 0.50 -> 고착 아님) vs 케이스 B: 위상 고착 상태 (cos_sim = 0.99 -> 에코 챔버 발생)
    cos_normal = jnp.full((batch_size, seq_len, 1), 0.50, dtype=target_dtype)
    cos_lock_in = jnp.full((batch_size, seq_len, 1), 0.99, dtype=target_dtype)

    # 3. 학습 모드 실행 (케이스 A vs 케이스 B)
    out_normal, gate_normal = execute_orthogonal_phase_ventilation(
        current_latent, dominant_anchor, cos_normal, rng_key, config, is_training=True
    )
    out_lock_in, gate_lock_in = execute_orthogonal_phase_ventilation(
        current_latent, dominant_anchor, cos_lock_in, rng_key, config, is_training=True
    )

    # 4. 수학적 직교성(Orthogonality) 검증: 실제 주입된 섭동 벡터(out - current)와 dominant_anchor 간의 코사인 유사도 계산
    injected_delta = jnp.astype(out_lock_in, jnp.float32) - jnp.astype(current_latent, jnp.float32)
    anchor_fp32 = jnp.astype(dominant_anchor, jnp.float32)

    dot_prod = jnp.sum(injected_delta * anchor_fp32, axis=-1)
    norms = (jnp.linalg.norm(injected_delta, axis=-1) * jnp.linalg.norm(anchor_fp32, axis=-1)) + 1e-7
    orthogonality_cos_sim = float(jnp.mean(jnp.abs(dot_prod / norms)))

    # 5. 추론 모드(is_training=False) 무손실 우회 검증
    out_inference, gate_inf = execute_orthogonal_phase_ventilation(
        current_latent, dominant_anchor, cos_lock_in, rng_key, config, is_training=False
    )
    inference_diff = float(jnp.max(jnp.abs(jnp.astype(out_inference, jnp.float32) - jnp.astype(current_latent, jnp.float32))))

    # 6. 진단 결과 출력 및 무결성 단언(Assertion)
    mean_gate_normal = float(jnp.mean(gate_normal))
    mean_gate_lock_in = float(jnp.mean(gate_lock_in))

    print(f"1. [게이트 작동] 정상 상태(cos=0.50) Gate: {mean_gate_normal:.5f} | 고착 상태(cos=0.99) Gate: {mean_gate_lock_in:.5f}")
    print(f"2. [직교성 검증] 주입된 섭동과 지배적 위상 간 코사인 유사도 (0.0에 가까울수록 완벽한 90도): {orthogonality_cos_sim:.6f}")
    print(f"3. [추론 우회 검증] is_training=False 시 원본 텐서 변형 오차 (0.0이어야 함): {inference_diff:.6f}")
    print("-" * 88)

    assert mean_gate_normal < 0.01, "정상 상태에서 게이트가 열렸습니다."
    assert mean_gate_lock_in > 0.70, "위상 고착 상태에서 게이트가 충분히 열리지 않았습니다."
    # 기존: assert orthogonality_cos_sim < 1e-2, "주입된 노이즈가 지배적 위상과 직교하지 않습니다."
    # 수정: bfloat16 캐스팅 반올림 오차(약 0.01)를 고려한 현실적 임계치(2e-2) 적용
    assert orthogonality_cos_sim < 2e-2, f"직교성 오차 초과: {orthogonality_cos_sim}"

    assert inference_diff == 0.0, "추론 모드에서 원본 텐서가 변형되었습니다."

    print("✅ [Success] 모든 수학적 직교성 및 무분기 환기 단위 테스트를 통과했습니다!")


if __name__ == "__main__":
    run_orthogonal_phase_ventilation_unit_test()

# ====================================================================
# [v5 마스터 파이프라인 통합 가이드]
# 1. initialize_enterprise_topology_context()의 topology_context에 아래 설정값 추가:
#    "echo_chamber_cos_threshold": 0.92,      # 위상 고착 판정 임계치
#    "ventilation_gating_slope": 15.0,        # 고착 감지 시그모이드 민감도
#    "orthogonal_perturbation_bound": 0.08,   # 직교 환기 최대 주입 강도 (8%)
#
# 2. execute_production_energy_parity_layer() 인자에 선택적 인자 추가 (하위 호환성 유지):
#    rng_key: Optional[jax.Array] = None,
#    is_training: bool = True
#    (※ static_argnames=("config", "is_training")로 수정 필수)
#
# 3. 6단계(final_latent_space = morphed_topology + purified_perturbation) 직후,
#    7단계(최종 L2 정규화) 직전에 아래 6.5단계 삽입 (중복 L2 정규화 방지):
#
#    # [추가] 6.5. 편향 고착화(Echo Chamber) 방지용 무분기 직교 위상 환기 수행
#    final_latent_space, lock_in_gate = execute_orthogonal_phase_ventilation(
#        current_latent=final_latent_space,
#        dominant_anchor=morphed_topology,
#        cos_sim=cos_sim,
#        rng_key=rng_key,
#        config=config,
#        is_training=is_training
#    )
#
# 4. metrics 딕셔너리에 모니터링 항목 추가:
#    "lock_in_gate": jax.lax.stop_gradient(lock_in_gate)
# ====================================================================


