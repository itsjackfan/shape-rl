import json
from types import SimpleNamespace

import pytest
import torch

from shape_rl.paired_credit import PairedControl, counterfactual_delta, prefix_eligible
from shape_rl.witness_credit import (WitnessCredit, common_witness_pairs, gather_token_rows,
                                     preference_coefficients, witness_candidates)


def test_common_witness_excludes_both_candidates_and_keeps_finished_peers():
    rewards = torch.tensor([1.,1.,1.,1.,0.,0.,0.,0.])
    eligible = torch.tensor([True,True,True,False,False,False,False,False])
    lengths = torch.tensor([500,400,300,20,1000,1000,1000,1000])
    assert common_witness_pairs(rewards, eligible, lengths, 8, 'witness') == [(0,1,3),(0,2,3),(1,2,3)]
    assert common_witness_pairs(rewards, eligible, lengths, 8, 'gold') == [(0,1,-1),(0,2,-1),(1,2,-1)]
    assert common_witness_pairs(torch.zeros(8), eligible, lengths, 8, 'witness') == [(0,1,-1),(0,2,-1),(1,2,-1)]


def test_open_box_exclusion_does_not_change_physical_prefix_eligibility():
    tokenizer = SimpleNamespace(decode=lambda ids: r'work \boxed{' if 7 in ids else 'work')
    grader = SimpleNamespace(stops={99}, boundaries=lambda rows:[(len(r),len(r),None) for r in rows])
    closed = [1]*300
    opened = [7]+[1]*299
    assert witness_candidates([closed,opened], [(300,300,None)]*2, tokenizer) == [True,False]
    assert prefix_eligible(opened,grader,16384)


@pytest.mark.parametrize('reward',[0.,1.])
def test_preference_uses_factual_length_fixed_group_denominator_and_clipping(reward):
    rewards = torch.full((8,),reward)
    lengths = torch.tensor([512,1024,800,800,800,800,800,800])
    rows = {(0,2):0,(1,2):1}
    actual = preference_coefficients(rewards,lengths,[(0,1,2)],rows,torch.tensor([1.,-1.]).double(),2.,8)
    delta = counterfactual_delta(rewards.double(),8)
    expected = torch.zeros(8,dtype=torch.float64)
    expected[0],expected[1] = delta[0]*256/512/8,-delta[1]*256/1024/8
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)


def test_ragged_gather_retains_exact_tokens_and_empty_local_rows():
    globals_ = iter([torch.tensor([0,2,3,1]),torch.tensor([[0,0,0],[4,5,0],[6,7,8],[9,0,0]])])
    result = gather_token_rows([[],[4,5]],'cpu',lambda _:next(globals_))
    assert result == [[],[4,5],[6,7,8],[9]]
    assert gather_token_rows([[],[]],'cpu',lambda x:x) == [[],[]]


def test_zero_slope_preserves_physical_control_exactly(tmp_path,monkeypatch):
    physical = tmp_path/'fit.json'
    physical.write_text(json.dumps(dict(form='physical',live_reward_inverse_length=.03,live_inverse_length=.04,
        stop_only=dict(beta_stop=.5,beta_hidden=0.))))
    scalar = tmp_path/'scalar.json'
    scalar.write_text(json.dumps(dict(coefficients=dict(witness=0.))))
    estimator = WitnessCredit(physical,scalar,'unused')
    baseline = torch.tensor([.1,-.2,0.,0.,.3,0.,0.,0.])
    obs = dict(plain=torch.zeros(8),paired_coefficient=baseline.clone(),paired_replay={})

    def original(self,rewards,G,local,obs):
        self.metrics = dict(reader_seconds=0.,reader_prefill_tokens=0.,reader_flops=0.)
        return obs['plain']

    monkeypatch.setattr(PairedControl,'forward',original)
    actual = estimator(torch.zeros(8),8,slice(0,8),obs)
    assert actual is obs['plain'] and estimator.witness_reader is None
    torch.testing.assert_close(obs['paired_coefficient'],baseline,atol=0,rtol=0)
    assert estimator.metrics['witness_queries'] == 0
