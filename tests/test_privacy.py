from anisotropic_dp_sgd import PrivacyConfig, PrivacyTracker


def test_privacy_tracker_reports_positive_epsilon_after_one_step() -> None:
    tracker = PrivacyTracker(PrivacyConfig(delta=1e-5))
    tracker.step(noise_multiplier=1.0, sample_rate=0.1)

    assert tracker.epsilon() > 0.0
