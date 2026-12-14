import unittest
from copy import deepcopy
from ragcache.scoring import rank_group


def snapshot(counts,n):return {'n':n,'counts':{k:{'historical':h,'recent':r} for k,(h,r) in counts.items()}}


class ScoringTests(unittest.TestCase):
    def test_normalized_group_distributions_and_adaptive_weight(self):
        s=snapshot({'a':(20,10),'b':(20,10)},200)
        r=rank_group(['a','b'],s)
        self.assertEqual(r['p'],{'a':.5,'b':.5});self.assertEqual(r['q'],r['p'])
        self.assertEqual(r['D'],0);self.assertEqual(r['kappa'],160)
        self.assertAlmostEqual(r['recent_weight'],200/360)
        self.assertAlmostEqual(sum(r['scores'].values()),1)
    def test_max_divergence_and_global_n(self):
        s=snapshot({'a':(10,0),'b':(1,1)},200)
        r=rank_group(['a','b'],s)
        self.assertEqual(r['D'],1);self.assertEqual(r['kappa'],80)
        self.assertAlmostEqual(r['scores']['b'],200/280)
        self.assertEqual(r['ranked'][0],'b')
    def test_zero_denominator_fallbacks(self):
        old=rank_group(['a','b'],snapshot({'a':(10,0),'b':(20,0)},0))
        new=rank_group(['a','b'],snapshot({'a':(1,1),'b':(2,2)},3))
        self.assertEqual(old['mode'],'history_only');self.assertEqual(new['mode'],'recent_only')
        self.assertAlmostEqual(old['scores']['b'],2/3);self.assertAlmostEqual(new['scores']['b'],2/3)
    def test_ties_recent_then_stable_id(self):
        s=snapshot({'b':(1,1),'a':(1,1),'c':(1,1)},3)
        self.assertEqual(rank_group(['c','b','a'],s)['retained'],['a'])
        # Same p and q, hence same score, independent of group order.
        r=rank_group(['b','a'],snapshot({'a':(10,5),'b':(10,5)},10))
        self.assertEqual(r['ranked'],['a','b'])
    def test_invalid_counters_fail_closed(self):
        for s in [snapshot({'a':(0,0)},0),snapshot({'a':(1,2)},2),snapshot({'a':(1,1)},0),snapshot({'a':(1,1)},201)]:
            with self.subTest(s=s),self.assertRaises(ValueError):rank_group(['a'],s)
    def test_snapshot_is_frozen_but_new_group_recomputes_distribution(self):
        s=snapshot({'a':(11,1),'b':(2,2),'c':(100,0)},100);saved=deepcopy(s)
        first=rank_group(['a','b'],s);second=rank_group(['a','b','c'],s)
        self.assertNotEqual(first['p']['a'],second['p']['a'])
        self.assertEqual(s,saved)

    def test_equal_scores_prefer_recent_usage(self):
        r=rank_group(['a','b'],snapshot({'a':(4,1),'b':(4,3)},120))
        self.assertEqual(r['scores']['a'],r['scores']['b'])
        self.assertEqual(r['ranked'],['b','a'])

    def test_utility_and_max_anchored_ties(self):
        s=snapshot({"a":(3,2),"b":(3,2)},4)
        s["counts"]["a"]["page_utility_sum"]=.5
        s["counts"]["b"]["page_utility_sum"]=2.
        v=rank_group(["a","b"],s)
        self.assertEqual(v["retained"],["b"])
        self.assertAlmostEqual(v["scores"]["b"],.55)
        self.assertAlmostEqual(v["scores"]["a"],.5125)
        s["counts"]["b"]["page_utility_sum"]=.5+1e-14
        self.assertEqual(rank_group(["a","b"],s)["retained"],["b"])
        s["counts"]["b"]["page_utility_sum"]=None
        with self.assertRaises(ValueError):
            rank_group(["a","b"],s)
