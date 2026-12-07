import math
import pytest
from tests.elastic.group4_fast_reference import BankCredits, bf16, combine, error_metrics, token_plan

@pytest.mark.parametrize('count',range(9))
def test_group_counts_and_local_bypass(count):
    experts=[96+k for k in range(count)]+[-1]*(8-count)
    p=token_plan(0,0,experts)
    assert len(p['groups'])==(1 if count>=2 else 0)
    if count>=2:
        assert p['partial_mask']==1 and p['expected']==[0]
        assert p['groups'][1]['local']==list(range(count)) and p['groups'][1]['members']==[]
    else:assert p['partial_mask']==0

def test_three_partials_lowest_k_and_signed_order():
    experts=[120,216,312,96,192,288,0,-1]
    p=token_plan(0,31,experts)
    assert p['partial_mask']==7 and p['expected']==[0,1,2,6]
    assert [p['groups'][g]['reducer'] for g in (1,2,3)]==[5,9,13]
    r=combine(0,31,experts,[[1.0]]*7+[[math.nan]],[1,-1,1,-1,1,-1,2,math.nan])
    assert r['output']==[2.0]
    assert all(len(v['members'])==1 for v in p['groups'].values())

def test_ordered_bf16_contract_is_not_fp32_golden():
    r=combine(0,0,[96,120,0,-1,-1,-1,-1,-1],[[1.0],[1/256],[-1.0]]+[[math.nan]]*5,[1]*8)
    assert r['output']==[0] and r['fp32_golden']==[1/256]
    assert error_metrics(r['output'],r['fp32_golden'])['normalized_l2']==1
    assert combine(0,0,[-1]*8,[[math.nan]]*100,[math.nan]*8,width=4)['output']==[0]*4

def test_bank_credit_bs_changes_require_all_drained():
    b=BankCredits()
    for gen in range(1,11):
        b.begin(gen,32 if gen%2 else 128)
        for rank in range(15):b.release(rank,gen,True)
        with pytest.raises(RuntimeError):b.begin(gen+2,128)
        with pytest.raises(RuntimeError):b.release(15,gen,False)
        b.release(15,gen,True)
    b.credits[1]=[15]*16
    b.begin(11,32)

@pytest.mark.parametrize('partials',range(4))
def test_zero_to_three_partial_groups_and_samegroup_direct(partials):
    ranks=[]
    for group in range(1,partials+1):ranks.extend([group*4,group*4+1])
    ranks.extend([0]*(8-len(ranks)))
    experts=[rank*24+k for k,rank in enumerate(ranks)]
    p=token_plan(0,0,experts)
    assert len(p['groups'])==partials
    assert p['partial_mask']==sum(1<<(2*i) for i in range(partials))
    assert len(p['expected'])==8-partials
    if not partials:assert p['expected']==list(range(8)) and p['partial_mask']==0
