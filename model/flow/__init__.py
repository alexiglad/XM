from .flow_matching import FlowMatching
from .mean_flow import MeanFlow
from .scheduler import NoiseScheduler


def create_flow(
        ode_method,
        ode_step_size
):
    obj = FlowMatching(
        NoiseScheduler(), ode_method, ode_step_size
    )

    return obj


def create_mean_flow(
        flow_ratio,
        time_mu,
        time_sigma,
        adaptive_p,
        adaptive_c,
        inference_steps
):
    obj = MeanFlow(
        NoiseScheduler(), flow_ratio, time_mu, time_sigma, adaptive_p, adaptive_c, inference_steps
    )

    return obj
