def classify_llm_phases(num_params: int, sequence_length: int, batch_size: int, bytes_per_param: int, peak_flops: float, peak_bandwidth: float) -> dict:
    """
    Analyze prefill and decode phases of LLM inference using the Roofline Model.

    Args:
        num_params: Total number of model parameters
        sequence_length: Number of input tokens processed during prefill
        batch_size: Number of sequences processed in parallel during decode
        bytes_per_param: Memory footprint per parameter (e.g., 2 for FP16)
        peak_flops: Hardware peak compute throughput (FLOP/s)
        peak_bandwidth: Hardware peak memory bandwidth (bytes/s)

    Returns:
        Dictionary containing ridge_point and analysis dicts for 'prefill' and 'decode',
        each with total_flops, memory_bytes, arithmetic_intensity, bottleneck,
        achieved_flops, and utilization_percent.
    """
    
    ridge_point = round(peak_flops / peak_bandwidth, 4)

    prefill = {}

    prefill['total_flops'] = 2 * num_params * sequence_length
    prefill['memory_bytes'] = bytes_per_param * num_params
    prefill['arithmetic_intensity'] = round(prefill['total_flops'] / prefill['memory_bytes'], 4)

    prefill['bottleneck'] = 'memory-bound' if prefill['arithmetic_intensity'] < ridge_point else 'compute-bound'

    prefill['achieved_flops'] = round(min(peak_flops, prefill['arithmetic_intensity'] * peak_bandwidth), 4)
    prefill['utilization_percent'] = round(prefill['achieved_flops'] / peak_flops * 100, 4)

    decode = {}

    decode['total_flops'] = 2 * num_params * batch_size
    decode['memory_bytes'] = bytes_per_param * num_params
    decode['arithmetic_intensity'] = round(decode['total_flops'] / decode['memory_bytes'], 4)

    decode['bottleneck'] = 'memory-bound' if decode['arithmetic_intensity'] < ridge_point else 'compute-bound'

    decode['achieved_flops'] = round(min(peak_flops, decode['arithmetic_intensity'] * peak_bandwidth), 4)
    decode['utilization_percent'] = round(decode['achieved_flops'] / peak_flops * 100, 4)

    return {
        'ridge_point': ridge_point,
        'prefill': prefill,
        'decode': decode
    }
