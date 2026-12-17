"""A fast lap or a lucky familiar batch must not increase uncertainty."""
from motor_ppo.curriculum import scaled_ranges,perfect,next_level,can_promote


def report(success=1.,lap=5.1):
    return dict(eval_success_rate=success,eval_lap_s=lap)


def test_noise_does_not_increase_before_all_checks_pass():
    assert not can_promote(report(),report(.99),report(),200,200)
    assert not can_promote(report(.99),report(),report(),200,200)
    assert not can_promote(report(),report(),report(.99),200,200)
    assert not can_promote(report(),report(),None,200,200)
    assert not can_promote(report(),report(),report(),199,200)
    assert can_promote(report(),report(),report(),200,200)
    assert not perfect(report(),report(1.,None))


def test_small_steps_cap_and_disabled_delay():
    levels=[1.,1.25,1.5,1.75,2.]
    assert next_level(1.,levels)==1.25
    assert next_level(2.,levels) is None
    original=dict(mass_uniform_fraction=.01,observation_delay_ms=[0,0])
    result=scaled_ranges(original,1.25)
    assert result==dict(mass_uniform_fraction=.0125,observation_delay_ms=[0,0])
    assert original['mass_uniform_fraction']==.01


def test_perfect_completion_beats_faster_99_percent_candidate():
    from motor_ppo.robust_train import selection_score
    assert selection_score(report(),report(1.,5.2),1.) > selection_score(report(),report(.99,4.9),1.)


def test_99_percent_target_allows_promotion_but_98_does_not():
    assert can_promote(report(.99),report(.99),report(.99),200,200,.99)
    assert not can_promote(report(.99),report(.98),report(.99),200,200,.99)
    assert not can_promote(report(.99),report(.99),report(.98),200,200,.99)
