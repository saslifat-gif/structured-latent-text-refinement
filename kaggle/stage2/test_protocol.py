"""Offline, inference-only contracts for the matched comparison and selection."""
import inspect
import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch
from runtime import OUT, tokenizer, frozen
from sample import Generator
from continuous import EmbeddingPrior, encode_prompt, decode_logits, layout, length_grid
from held_out import checked_splits, corpus
from stories import prepare, split
from quality import corrupt, SoftReadout, score
from parallel import Pipeline, fixed_noise, spaced_positions, pick_indices, spaced_prior
from evaluate import structure, bootstrap, load_candidates, causal_nll
from fusion import project, evidence
from selection import run_batch, shortlist
from compare_outputs import verify_rows
from verifier import contenders, choose
from details import evaluate as check_details

torch.set_num_threads(4)


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()
        cls.held = checked_splits()
        _,train = split(corpus())
        cls.x,cls.y,cls.lens = prepare(cls.tok,train[:1000],cls.held)

    def test_splits_and_pilot(self):
        self.assertEqual(len(self.held["confirm"]),512)
        path = OUT/"gaussian/output/samples-1500.json"
        if path.exists():
            saved = [(r["prompt"],r["reference"]) for r in json.loads(path.read_text())]
            self.assertEqual(saved,self.held["pilot"])
            with self.assertRaises(ValueError):
                load_candidates([("same",path,"generated"),("same",path,"reference")])

    def test_no_target_arguments(self):
        from phrase_cost import rank_opening
        for method in (Generator.sample, EmbeddingPrior.sample, Pipeline.predict, spaced_prior, project, run_batch, contenders,rank_opening):
            names = set(inspect.signature(method).parameters)
            self.assertFalse(names.intersection(("target","lengths","mask","reference","y","draft")))

    def test_phrase_cost_agrees_with_enumeration(self):
        from itertools import product
        from math import prod
        from phrase_cost import expected_cost, WIDTH
        words=torch.tensor([[[1,2,11,12],[3,4,13,14],[5,6,15,16],[7,8,17,18]]])
        prob=torch.tensor([[[.62,.38,0.,0.],[.75,.25,0.,0.],[.9,.1,0.,0.],[.73,.27,0.,0.]]])
        index={(1,):.25,(3,):.2,(5,):.07,(7,):1.,(2,4):.75,(3,5):.3,(1,3,5):.8,(2,3,5):.45}
        table=[]
        for n in (1,2,3):
            pairs=sorted((sum(t*WIDTH**j for j,t in enumerate(k)),v) for k,v in index.items() if len(k)==n)
            table.append(tuple(torch.tensor(t) for t in zip(*pairs)))
        # Enumerate independent events at each slot, then take the largest expected
        # penalty for the phrase sizes sharing that final position.
        for active in (0,1,2,3,4):
            total=0
            for end in range(1,active+1):
                costs=[]
                for n in range(1,min(3,end)+1):
                    value=0.
                    for order in product(range(2),repeat=n):
                        ids=tuple(int(words[0,i,j]) for i,j in enumerate(order,end-n))
                        chance=prod(float(prob[0,i,j]) for i,j in enumerate(order,end-n))
                        value+=index.get(ids,0)*chance
                    costs.append(value)
                total+=max(costs)
            soft=SimpleNamespace(indices=words,probability=prob,content=torch.arange(4)[None,:]<active)
            self.assertAlmostEqual(expected_cost(soft,table).item(),total,places=6)

    def test_fresh_plan_has_no_extra_text(self):
        from fresh import ROOT as FRESH,setup,SEED,check
        from phrase_cost import load_table
        self.assertEqual(sum(len(keys) for keys,_ in load_table("cpu")),570)
        if (FRESH/"openings.json").exists():
            prompts=setup()
            self.assertEqual(len(prompts),96)
            self.assertTrue(all(type(p) is str and len(self.tok.encode(p))<=32 for p in prompts))
            self.assertTrue(set(prompts).isdisjoint(p for group in self.held.values() for p,_ in group))
        row=dict(prompt="Test",seed=SEED,cost=[0]*32,candidates=[str(j) for j in range(32)],
                 objectives={},indices={},choices={})
        for mode in ("specific","joint","clarity","blend"):
            row["objectives"][mode]=list(range(32))
            row["indices"][mode]=31
            row["choices"][mode]="31"
        check(row,"Test",SEED)
        row["cost"][3]=.3
        with self.assertRaises(AssertionError):
            check(row,"Test",SEED)

    def test_noise_pairing(self):
        first = fixed_noise(9,0,3,16,"cpu").reshape(3,16,32,50)
        split = fixed_noise(9,1,2,4,"cpu").reshape(2,4,32,50)
        self.assertTrue(torch.equal(first[1:,:4],split))
        self.assertEqual(torch.unique(first[:,:,0,-1]).numel(),48)
        self.assertFalse(torch.equal(first[0],fixed_noise(10,0,1,16,"cpu")))

    def test_spacing_covers_every_slot(self):
        for steps in (8,16,18):
            size = length_grid().sum(1,keepdim=True)
            open_mask = torch.arange(32)[None] < size
            conf = torch.rand(open_mask.shape).clamp_min(1e-6).log()
            for i in range(steps):
                needed = (size*(i+1)+steps-1)//steps - (size-open_mask.sum(1,keepdim=True))
                chosen=spaced_positions(conf,open_mask,needed,(31+steps-1)//steps)
                self.assertTrue(torch.equal(chosen.sum(1,keepdim=True),needed))
                self.assertFalse((chosen & ~open_mask).any())
                open_mask &= ~chosen
            self.assertFalse(open_mask.any())
        # Equal probabilities prefer separated slots until only neighbors remain.
        equal=spaced_positions(torch.ones(1,5),torch.ones(1,5,dtype=torch.bool),
                               torch.tensor([[3]]),3)
        self.assertEqual(equal.tolist(),[[True,False,True,False,True]])

    def test_selection_only_uses_its_own_draws(self):
        features = {k:torch.zeros(32) for k in ("adj","repeat3","copy4","boundary","special",
                    "odd_mean","odd_peak","odd_rate","real","match","consistent")}
        features["real"] = torch.arange(32).float()
        features["adj"][31] = 100.
        picks = pick_indices(features,16,("joint","coherence","fluency","structure"))
        self.assertEqual(picks["single"].tolist(),[0,0])
        self.assertEqual(picks["joint4"].tolist(),[3,3])
        self.assertEqual(picks["joint8"].tolist(),[7,7])
        self.assertEqual(picks["joint16"].tolist(),[15,14])
        self.assertEqual(picks["structure16"].tolist(),[0,0])
        features["odd_mean"][15] = 100.
        self.assertEqual(pick_indices(features,16,("joint",))["joint16"].tolist(),[14,14])

    def test_reconsideration(self):
        from parallel import RECIPES
        from reconsider import groups
        class MockPrior(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.table = torch.nn.Embedding(1100,12)
                self.net = torch.nn.Module()
                self.net.cls = torch.nn.Linear(12,1100)
            def embed(self,x):
                return self.table(x)
            def features(self,x,state,attention,mark):
                return state + (state*attention.unsqueeze(-1)).mean(1,keepdim=True)
            def choose_lengths(self,x,q):
                return torch.tensor([[6,7,8],[10,10,11]])
        net=MockPrior().eval()
        x=self.x[:2]
        noise=fixed_noise(64,7,2,1,"cpu")
        for name in ("review","twice","cascade","quick"):
            state,lens=spaced_prior(net,x,noise,RECIPES[name])
            content,sep,_=layout(lens,32)
            for sweep in range(RECIPES[name].sweeps):
                parts=list(groups(content,noise,sweep))
                self.assertTrue(torch.equal(sum(m.long() for m in parts),content.long()))
                for m in parts:
                    self.assertFalse((m[:,:-1]&m[:,1:]).any())
            baseline=net.embed(sep.long()*102)
            self.assertTrue(torch.equal(state[~content],baseline[~content]))
            self.assertTrue(torch.isfinite(state).all())

    def test_support_gate_and_ambiguity(self):
        table=torch.eye(4)
        states=torch.tensor([[[0.,0.,1.,0.],[1.,1.,1.,1.],[1.,0.,0.,0.]]])
        active=torch.tensor([[True,True,False]])
        bonus=evidence(states,table,active)
        self.assertTrue(torch.equal(bonus[0,0],table[2]))
        self.assertFalse(bonus[0,1:].any())

    def test_terminal_text_selection(self):
        words=["one","two","three","four"]
        group=contenders("Opening.",words,[4.,3.,5.,1.],2)
        self.assertEqual(group["pool"],[2,0])
        picked=choose([group],[3.,5.])[0]
        self.assertEqual(picked["verified"],words[0])
        with self.assertRaises(ValueError):
            choose([group],[0.])

    def test_saved_indices_and_candidate_integrity(self):
        values={"joint":torch.tensor([5.,3.,2.,8.,1.,7.,3.,0.])}
        ix=shortlist(values,2,4)
        self.assertEqual(ix["joint4"],[3,1])
        cfg={"draws":4,"selection":"joint"}
        row=dict(candidates=["first","next","third","chosen"],plans=[[6,7,8]]*4,
                 indices={"selected":3,"joint4":3,"single":0},selected="chosen",
                 single="first",joint4="chosen",objectives={"joint":[5.,3.,2.,8.]})
        verify_rows([row],cfg)
        with self.assertRaises(AssertionError):
            verify_rows([{**row,"selected":"edited winner"}],cfg)
        with self.assertRaises(AssertionError):
            verify_rows([{**row,"objectives":{"joint":[17.,1.,2.,8.]}}],cfg)
        with self.assertRaises(ValueError):
            shortlist({"joint":torch.tensor([float("nan")])},1,1)

    def test_prompt_details_only_when_supported(self):
        terms=[{"name":["benedict","mary"],"number":["40th"]}]
        rows=[{"prompt":"Benedict saw Mary at his 40th birthday.",
               "nearest":"Benedict liked his 40th birthday.",
               "plain":"Jonas liked his 4th birthday.",
               "assisted":"benedict liked his 40th birthday."}]
        checks=check_details(rows,terms,["plain","assisted"])["counts"]["both"]
        self.assertEqual(checks["mentioned"],3)
        self.assertEqual(checks["projected"],2)
        self.assertEqual(checks["lost"],{"plain":2,"assisted":0})

    def test_independent_review_subsets(self):
        from blind_review import assignments
        from screen import plan,records,masked,reveal
        first={ix for ix,_ in assignments()}
        self.assertEqual(len(first),64)
        self.assertTrue(first.isdisjoint(plan("extra")[1]))
        self.assertTrue(set(plan("sampling")[1]).isdisjoint(plan("base")[1]))
        self.assertEqual(len({i for p in ("sampling","base","pace","compare_cool") for i in plan(p)[1]}),96)
        names,ids=plan("extra")
        rows=masked("extra",{k:[dict(prompt=str(i),text="IDENTICAL") for i in range(512)]
                             for k in names})
        self.assertEqual(len(rows),len(ids))
        self.assertEqual([int(r["opening"]) for r in rows],[i for i,_ in records("extra")])
        with self.assertRaises(AssertionError):
            reveal("extra",rows,["122"]*64)

    def test_memory_mapped_classifier(self):
        from accelerate import init_empty_weights
        from transformers import AutoModelForSequenceClassification, Qwen3Config
        from offline_text import FloatLinear, SelectedEmbedding, prepare_cpu
        # Inference-only miniature checkpoint. Preserve the original rotary buffers.
        config=Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                           head_dim=8, pad_token_id=0, num_labels=1, use_cache=False)
        def make():
            return AutoModelForSequenceClassification.from_config(config,
                       attn_implementation="sdpa", dtype=torch.float32)
        baseline=make().eval().requires_grad_(False)
        weights={k:v.bfloat16() for k,v in baseline.state_dict().items()}
        baseline.load_state_dict(weights,strict=True)
        with init_empty_weights(include_buffers=False):
            small=make()
        small.load_state_dict(weights,strict=True,assign=True)
        small=prepare_cpu(small)
        self.assertIsInstance(small.score,FloatLinear)
        self.assertIsInstance(small.model.embed_tokens,SelectedEmbedding)
        self.assertEqual(small.model.embed_tokens.weight.data_ptr(),weights["model.embed_tokens.weight"].data_ptr())
        self.assertFalse(any(p.requires_grad for p in small.parameters()))
        ids=torch.tensor([[1,12,5,8,0,0],[1,9,17,2,14,8]])
        with torch.inference_mode():
            def predict(net):
                return net(input_ids=ids,attention_mask=ids.ne(0).long()).logits
            torch.testing.assert_close(predict(baseline),predict(small),atol=1e-6,rtol=1e-6)

    def test_masked_differences_preserve_ties(self):
        from matched import draw
        from mechanism_read import ARMS,ordered_indices,packet,summarize
        matched=[i for i,_ in draw(range(512))]
        remaining=ordered_indices(matched)
        self.assertEqual(len(set(remaining)),276)
        self.assertTrue(set(remaining).isdisjoint(matched))
        tables={k:[dict(prompt="X",text="ONE" if k!="nearest" else "two"),
                   dict(prompt="Y",text="SAME")] for k in ARMS}
        samples,records=packet(tables,[0,1])
        self.assertEqual(len(samples),1)
        self.assertEqual(len(samples[0]["endings"]),2)
        g="".join("2" if s=="one" else "1" for s in samples[0]["endings"])
        report=summarize(samples,records,[g])
        self.assertEqual(report["contrasts"]["nearest"]["higher"],1)
        self.assertEqual(report["contrasts"]["no_flow"]["tied"],2)
        self.assertEqual(report["contrasts"]["nearest"]["usable_difference"]["difference"],.5)
        self.assertNotIn("ratings",report["items"][1])
        with self.assertRaises(AssertionError):
            summarize(samples,records,["111"])

    def test_length_matched_sample(self):
        from matched import draw, ARMS, N
        from blind_review import assignments
        from pool_read import orders
        from screen import plan
        selection=draw(range(420))
        self.assertEqual(selection,draw(reversed(range(420))))
        unused={ix for ix,_ in selection}
        self.assertEqual(len(unused),N)
        self.assertTrue(unused.isdisjoint(i for i,_ in assignments()))
        self.assertTrue(unused.isdisjoint(i for i,_ in orders()))
        self.assertTrue(unused.isdisjoint(plan("extra")[1]))
        self.assertTrue(all(set(arm)==set(ARMS) for _,arm in selection))

    def test_local_choices_use_unchanged_draws(self):
        from demo import ordered_choices,continue_story
        row=dict(joint4="bird",single="water",indices={"joint4":1},
                 candidates=["water","bird","cat","fish"],objectives={"joint":[.1,.8,.8,.6]})
        choices=ordered_choices(row,"joint")
        self.assertEqual([r["draw"] for r in choices],[2,3,4,1])
        self.assertEqual(ordered_choices(dict(candidates=["once"]),"joint"),[dict(draw=1,ending="once")])
        with patch("demo.run_batch",return_value=[row]) as generate:
            response=continue_story(SimpleNamespace(tok=self.tok,reader=None),"A short story.",1,4,
                                    "base","joint",top=3)
        self.assertEqual(generate.call_count,1)
        self.assertEqual(response["choices"],choices[:3])
        self.assertEqual(response["ending"],response["choices"][0]["ending"])
        self.assertEqual(response["selected_index"],2)

    def test_terminal_score_cannot_rewrite_primary(self):
        from demo import continue_story
        pipe=SimpleNamespace(tok=self.tok,reader=object())
        candidate=[f"Ending {j}" for j in range(8)]
        row=dict(blend8=candidate[5],single=candidate[0],indices={"blend8":5},
                 candidates=candidate,objectives={"blend":[0,1,2,3,4,7,6,5]})
        with patch("demo.run_batch",return_value=[row]),patch("verifier.classify",return_value=list(range(8))):
            response=continue_story(pipe,"A short story.",1,8,"base","blend",True,14,(None,None))
        self.assertEqual(response["first_draw"],candidate[0])
        self.assertEqual(response["ending"],candidate[5])
        self.assertEqual(response["text_choice"],candidate[0])
        self.assertEqual(response["selected_index"],6)
        with self.assertRaises(ValueError):
            continue_story(pipe,"Very long "*50,1,8,"base","blend")

    def test_cpu_shortlist_limits_scoring_before_classification(self):
        from demo import continue_story
        pipe=SimpleNamespace(tok=self.tok,reader=object())
        items=[f"Ending {i}" for i in range(32)]
        row=dict(joint32=items[0],single=items[0],indices={"joint32":0},
                 candidates=items,objectives={"blend":list(range(32)),"joint":list(range(32,0,-1))})
        evaluated=[]
        def classify(tok,model,groups,batch):
            group,=groups
            evaluated.append(group["pool"])
            return [2 if j==4 else 1 if j==27 else 0 for j in group["pool"]]
        with patch("demo.run_batch",return_value=[row]),patch("verifier.classify",side_effect=classify):
            args=(pipe,"An opening.",1,32,"together","joint",True,14,(None,None))
            full=continue_story(*args)
            restricted=continue_story(*args,shortlist_only=True)
        self.assertEqual(evaluated,[list(reversed(range(32))),list(reversed(range(24,32)))])
        self.assertEqual(full["text_choice"],items[4])
        self.assertNotIn("text_choice",restricted)
        self.assertEqual(restricted["text_scored"],8)
        self.assertEqual(full["text_scored"],32)
        self.assertEqual(restricted["shortlist_index"],28)
        self.assertEqual(restricted["shortlist_choice"],items[27])
        self.assertEqual(full["shortlist_choice"],restricted["shortlist_choice"])
        self.assertEqual(restricted["ending"],full["ending"])
        with self.assertRaises(ValueError):
            continue_story(*args[:8],shortlist_only=True)

    def test_fact_score_uses_single_opening_and_ignores_padding(self):
        from grounding import recover,groups,run
        from transformers import BertConfig,BertForMaskedLM
        from stories import prompt_ids
        self.assertEqual(list(inspect.signature(run).parameters),["model","head","prompt","seed"])
        x=prompt_ids(self.tok,["The package arrived. It was unopened."]*2)
        spans=groups(self.tok,x[0])
        words=[self.tok.decode(x[0,ix]) for ix in spans]
        self.assertEqual(words,["it","was","unopened"])
        with torch.random.fork_rng():
            torch.manual_seed(748)
            cfg=BertConfig(vocab_size=self.tok.vocab_size,hidden_size=16,num_hidden_layers=1,
                           num_attention_heads=2,intermediate_size=32)
            net=BertForMaskedLM(cfg).eval().requires_grad_(False)
            model=SimpleNamespace(encoder=net.bert,tok=self.tok)
            lens=torch.tensor([[6,6,6]]*2)
            vals=torch.randn(2,32,self.tok.vocab_size)
            vals[1,:18]=vals[0,:18]
            delta=recover(model,net.cls,x,vals,lens)
            self.assertTrue(torch.isfinite(delta).all())
            self.assertAlmostEqual(float(delta[0]),float(delta[1]),places=5)
            x[1,3]=2888
            with self.assertRaises(AssertionError):
                recover(model,net.cls,x,vals,lens)

    def test_matched_prompt_probe(self):
        from counterfactual import openings
        from diagnostics import strip_terms,identify,pairs
        inputs=list(openings())
        ids=self.tok([p for group,_ in inputs for p in group],add_special_tokens=False).input_ids
        self.assertEqual(len({tuple(k) for k in ids}),32)
        self.assertLessEqual(max(map(len,ids)),30)
        self.assertEqual(len({s for _,s in inputs}),16)
        masked=strip_terms("JAN had 15 apples in January.",dict(name=["jan"],number=["15"]))
        self.assertEqual(masked,"had apples in january.")
        sim=torch.eye(10)
        none=sim.clone().fill_diagonal_(-10).topk(9,1).indices
        self.assertEqual(identify(sim,none)["first"],10)
        self.assertEqual(identify(torch.zeros_like(sim),none)["first"],0)
        self.assertEqual(pairs([1]*6,[0]*6)["exact_two_sided"],.03125)
        self.assertEqual(pairs([1,0],[1,0])["exact_two_sided"],1.)

    def test_uniform_subsets_and_ties(self):
        from itertools import permutations
        import numpy as np
        from budget_curve import probabilities,ranking_percentile
        for values in ([3.,3.,8.,1.,4.],[1.]*5,[1.,2.,3.,4.,5.]):
            self.assertAlmostEqual(ranking_percentile(values).mean(),.5)
            for k in range(1,6):
                winners=[max(ix,key=values.__getitem__) for ix in permutations(range(len(values)),k)]
                expected=np.bincount(winners,minlength=len(values))/len(winners)
                np.testing.assert_allclose(probabilities(values,k),expected)

    def test_sentence_windows_and_mask_loss(self):
        from events import PLANS,schedule,select_positions,mask_events
        for recipe in PLANS.values():
            lengths=length_grid().clamp_max(recipe.cap)
            counts=schedule(lengths,recipe)
            self.assertTrue(torch.equal(counts.sum(0),lengths))
            self.assertGreaterEqual(int(lengths.sum(-1).min()),20)
            content,_,codes=layout(lengths,32)
            membership=(codes.unsqueeze(2)-1)//3==torch.arange(3)
            left=content.clone()
            for n in counts:
                take=select_positions(torch.rand(content.shape),left,membership,n)
                self.assertTrue(torch.equal((take[:,:,None]&membership).sum(1),n))
                left &= ~take
            self.assertFalse(left.any())
            for t in (0.,.25,.7,1.):
                p=torch.full((len(left),1),t)
                hidden,weight=mask_events(content,codes,torch.rand(left.shape),torch.full_like(p,recipe.delay/18),p)
                self.assertTrue(hidden.any(1).all())
                self.assertFalse((hidden&~content).any())
                self.assertTrue(torch.allclose(weight.sum(1),torch.ones(len(left))))

    def test_full_and_shortlist_classifier(self):
        group=contenders("Two sentences.",[str(i) for i in range(32)],list(range(32)),32)
        out,=choose([group],list(range(32)))
        self.assertEqual(out["verified"],"0")
        self.assertEqual(out["verified8"],"24")
        self.assertEqual(out["index8"],24)

    def test_clean_layout(self):
        lens = length_grid()
        visible, stop, style = layout(lens,32)
        self.assertTrue(torch.equal(visible.sum(1),lens.sum(1)))
        self.assertTrue(torch.equal(stop.long().argmax(1),lens.sum(1)))
        self.assertTrue((stop.sum(1)==1).all())
        self.assertTrue(torch.equal(style.ne(0),visible))
        self.assertTrue(torch.equal(style.gather(1,lens.cumsum(1)-1),
                                    torch.tensor([3,6,9])[None].expand(len(lens),3)))
        self.assertEqual(self.tok.convert_ids_to_tokens([999,1012,1029]),["!",".","?"])

    def test_negative_ends(self):
        word = torch.nn.Embedding(30522,48)
        x,y,lens = self.x,self.y,self.lens
        for seed in (8,67):
            torch.manual_seed(seed)
            for category in range(5):
                a,b,kind = corrupt(x,y,lens,word,torch.full((len(x),),category))
                self.assertTrue((b.eq(102).sum(1)==1).all())
                self.assertTrue(torch.all(b.gather(1,b.ne(0).sum(1,keepdim=True)-1)==102))
                self.assertFalse((b.eq(0)[:,:-1]&b.ne(0)[:,1:]).any())
                if category==0:
                    self.assertTrue(torch.equal(a,x) and torch.equal(b,y))
                if category in (1,2,3):
                    self.assertTrue(((a!=x).any(1)|(b!=y).any(1)).float().mean()>.95)

    def test_output_contract(self):
        x = self.x[:1]
        lengths = torch.tensor([[6,6,6]])
        sequence = torch.tensor(([2002,2001,2025,2183,2188,1012]*3)+[102]+[0]*13)[None]
        logits = torch.full((1,32,30522),-30.).scatter_(-1,sequence.unsqueeze(-1),60.)
        soft = SoftReadout.from_logits(logits,lengths)
        table = torch.nn.Embedding(30522,16)
        self.assertTrue(torch.equal(table(sequence),soft.embed(table)))
        features = soft.hand_checks(x)
        self.assertEqual(features["boundary"].item(),0.)
        self.assertGreater(features["repeat3"].item(),0.)
        self.assertLess(score(features,"structure").item(),0.)

    def test_metrics(self):
        self.assertTrue(structure("Hi","He left. It rained. He ran!")["three_ends"])
        self.assertTrue(structure("Hi","he he he")["adjacent"])
        self.assertTrue(structure("we left at five today","we left at five today.")["prompt_5gram"])
        self.assertFalse(structure("Hi","")["terminal"])
        same = [{"terminal":True},{"terminal":False}]
        self.assertEqual(bootstrap(same,same,50)["terminal"],[0,0,0,2])

    def test_suffix_nll(self):
        from transformers import AutoModelForCausalLM,AutoTokenizer
        tok = AutoTokenizer.from_pretrained("openai-community/gpt2",local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2",local_files_only=True).eval()
        prompts = ["the day was long.", "they ate.", "on the farm."]
        endings = ["a breeze picked up.", "", "it rained."]
        rows = causal_nll(model,tok,prompts,endings,"cpu",3)
        self.assertEqual(rows[1]["tokens"],0)
        with torch.inference_mode():
            for i in (0,2):
                x=tok.encode(prompts[i])
                y=tok.encode(" "+endings[i])
                inp=torch.tensor([x+y])
                labels=inp.clone()
                labels[:,:len(x)]=-100
                self.assertAlmostEqual(model(inp,labels=labels).loss.item(),rows[i]["mean_nll"],places=4)

    def test_frozen_readout_and_prompt_separation(self):
        enc,dec = frozen()
        x = self.x[:2]
        y1,y2 = self.y[:2,:32],self.y[1:3,:32]
        with torch.inference_mode():
            c = encode_prompt(x,enc,dec)
            def joint(y):
                xy = torch.cat((x,y),1)
                return dec.compress(enc(xy,attention_mask=xy.ne(0).long()).last_hidden_state)
            a,b = joint(y1),joint(y2)
            self.assertGreater((a[:,:32]-b[:,:32]).abs().max().item(),.001)
            self.assertTrue(torch.equal(c,encode_prompt(x,enc,dec)))
            self.assertFalse(c.masked_select(x.eq(0).unsqueeze(-1)).any())
            z=a[:,32:]
            fast=decode_logits(c,z,dec)
            slow=dec.decode_from_latent(torch.cat((c,z),1))[:,32:]
            torch.testing.assert_close(fast,slow,atol=2e-5,rtol=2e-5)


if __name__=="__main__":
    unittest.main(verbosity=2)
