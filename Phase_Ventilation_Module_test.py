#직교 섭동 및 고착 감지 JAX 커널 코드 작성 (CR_egregore_jax_test_v2.py에 바로 꽂아 넣을 수 있는 무분기 JAX 함수 구현)
# jax-softmax-bypass 저장소와 통합 및 젬마 분기변화 사용 모듈 예시


import jax
import jax.numpy as jnp
from typing import Dict, Any, Tuple

@jax.jit(static_argnames=("config",))
def execute_orthogonal_phase_ventilation(
    current_latent: jax.Array,
    dominant_anchor: jax.Array,
    cos_sim: jax.Array,
    rng_key: jax.Array,
    config: Dict[str, Any]
) -> Tuple[jax.Array, jax.Array]:
    """
    [KR] 코사인 유사도 과포화(위상 고착)를 무분기 방식으로 감지하고, 
         지배적 위상 벡터와 수학적으로 직교(Orthogonal)하는 탐색 섭동을 주입합니다.
    [EN] Detects phase lock-in via branchless gating and injects Gram-Schmidt orthogonal 
         exploration perturbations while strictly conserving L2 energy parity.
    """
    # 0. 정적 설정 컨텍스트 언팩 및 수치 가드레일 바인딩
    safety_eps = config.get("backpropagation_safety_epsilon", 1e-7)
    lock_in_threshold = config.get("echo_chamber_cos_threshold", 0.92)
    ventilation_slope = config.get("ventilation_gating_slope", 15.0)
    max_ventilation_bound = config.get("orthogonal_perturbation_bound", 0.08)

    target_axis = -1
    target_dtype = current_latent.dtype

    # ====================================================================
    # 1. 무분기 위상 고착 감지기 (Branchless Phase Lock-in Detector)
    # ====================================================================
    # cos_sim이 lock_in_threshold(예: 0.92)를 초과할수록 1.0에 수렴하는 연속 게이트 산출
    # 하드웨어 워프 발산(if-else) 없이 시그모이드 멀티플렉서로 개입 강도 결정
    lock_in_deviation = cos_sim - jnp.astype(lock_in_threshold, target_dtype)
    lock_in_gate = jax.nn.sigmoid(jnp.astype(ventilation_slope, target_dtype) * lock_in_deviation)

    # ====================================================================
    # 2. 그람-슈미트(Gram-Schmidt) 직교 탐색 벡터 도출
    # ====================================================================
    # 현재 잠재 공간과 동일한 형상의 무작위 탐색 기저 생성
    raw_noise = jax.random.normal(rng_key, shape=current_latent.shape, dtype=target_dtype)

    # 지배적 위상(dominant_anchor) 방향의 단위 벡터 정규화
    anchor_norm = jnp.linalg.norm(dominant_anchor, axis=target_axis, keepdims=True)
    unit_dominant = dominant_anchor / (anchor_norm + safety_eps)

    # 무작위 벡터에서 지배적 위상 성분을 사영(Projection) 후 차감하여 순수 직교 벡터(v_perp) 추출
    # v_perp = raw_noise - <raw_noise, unit_dominant> * unit_dominant
    projection_coeff = jnp.sum(raw_noise * unit_dominant, axis=target_axis, keepdims=True)
    orthogonal_vector = raw_noise - (projection_coeff * unit_dominant)

    # 직교 벡터에 대한 분모 제로 방어형 L2 정규화
    ortho_norm = jnp.linalg.norm(orthogonal_vector, axis=target_axis, keepdims=True)
    unit_orthogonal = orthogonal_vector / (ortho_norm + safety_eps)

    # ====================================================================
    # 3. 에너지 보존형 위상 환기 결합 (L2 Norm = 1.0 불변량 수호)
    # ====================================================================
    # 고착 게이트(lock_in_gate)가 열릴 때만 최대 허용 한도(max_ventilation_bound) 내에서 직교 성분 주입
    ventilation_injection = lock_in_gate * jnp.astype(max_ventilation_bound, target_dtype) * unit_orthogonal
    ventilated_latent = current_latent + ventilation_injection

    # 최종 잠재 공간의 L2 Norm을 정확히 1.0으로 재정규화하여 에너지 항상성 유지
    final_norm = jnp.linalg.norm(ventilated_latent, axis=target_axis, keepdims=True)
    conserved_ventilated_weights = ventilated_latent / (final_norm + safety_eps)

    return conserved_ventilated_weights, lock_in_gate



#기존 마스터 커널인 execute_production_energy_parity_layer의 6단계(매니폴드와 섭동 결합)와 7단계(최종 L2 정규화) 사이에 위 함수를 삽입
#"echo_chamber_cos_threshold": 0.92,      # 위상 고착 판정 임계치
#"ventilation_gating_slope": 15.0,        # 고착 감지 시그모이드 민감도
#"orthogonal_perturbation_bound": 0.08,   # 직교 환기 최대 주입 강도 (8%)

#2. execute_production_energy_parity_layer() 내부 결합:
# 함수 인자에 rng_key: jax.Array를 추가합니다.
#	 final_latent_space = morphed_topology + purified_perturbation 직후에 아래 코드를 호출합니다.

# [추가] 6.5. 편향 고착화(Echo Chamber) 방지용 무분기 직교 위상 환기 수행
#conserved_weights, lock_in_gate = execute_orthogonal_phase_ventilation(
#    current_latent=final_latent_space,
#    dominant_anchor=morphed_topology,
#    cos_sim=cos_sim,
#    rng_key=rng_key,
#    config=config
#)

#이후 metrics 딕셔너리에 "lock_in_gate": jax.lax.stop_gradient(lock_in_gate)를 추가하면, 추론 및 학습 중 언제 위상 고착이 감지되어 직교 환기가 작동했는지 실시간으로 모니터링

