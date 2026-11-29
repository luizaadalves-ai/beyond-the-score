"""Synthetic smoke test. Does not publish or create real player rankings."""
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
import build

def fixture(mid,home_goals,away_goals):
    home={'home_team_id':1,'home_team_name':'Test Home'};away={'away_team_id':2,'away_team_name':'Test Away'}
    meta={'match_id':mid,'home_team':home,'away_team':away,'home_score':home_goals,'away_score':away_goals,'match_date':'2024-01-01'}
    events=[]
    def add(typ,team,minute,player=None,**kw):
        x={'id':f'{mid}-{len(events)}','index':len(events),'type':{'name':typ},'team':{'id':team},'minute':minute,'second':0,'period':1 if minute<45 else 2,**kw}
        if player is not None:x['player']={'id':player,'name':f'Test player {player}'};x['position']={'name':'Center Midfield'}
        events.append(x);return x
    for s in (1,2):
        add('Starting XI',s,0,tactics={'lineup':[{'player':{'id':s*100+i,'name':f'Test player {s*100+i}'},'position':{'name':'Center Midfield'}} for i in range(1,12)]})
    key=add('Pass',1,10,101,location=[40,30],**{'pass':{'end_location':[85,35]}})
    add('Shot',1,11,102,shot={'outcome':{'name':'Saved'},'statsbomb_xg':0.2,'key_pass_id':key['id'],'type':{'name':'Open Play'}})
    add('Ball Recovery',2,14,201)
    for i in range(home_goals):add('Shot',1,20+i,102,shot={'outcome':{'name':'Goal'},'statsbomb_xg':0.4,'type':{'name':'Open Play'}})
    for i in range(away_goals):add('Shot',2,30+i,202,shot={'outcome':{'name':'Goal'},'statsbomb_xg':0.4,'type':{'name':'Open Play'}})
    add('Substitution',1,45,101,substitution={'replacement':{'id':199,'name':'Test player 199'}})
    add('Shot',1,65,102,shot={'outcome':{'name':'Off T'},'statsbomb_xg':0.1,'type':{'name':'Open Play'}})
    add('Miscontrol',2,70,201)
    return meta,events

def main():
    source={}
    for idx,(c,s,t) in enumerate(build.TOURNAMENTS):
        mm=[]
        for i,(h,a) in enumerate([(1,0),(0,1),(1,1),(2,0),(0,0)]):
            mid=idx*100+i+1;meta,ev=fixture(mid,h,a);mm.append(meta);source[f'events/{mid}.json']=ev
        source[f'matches/{c}/{s}.json']=mm
    old=build.fetch;build.fetch=lambda rel,cache:source[rel]
    try:
        with tempfile.TemporaryDirectory() as out:
            build.run('unused',out)
            p=pd.read_csv(Path(out)/'players.csv');t=pd.read_csv(Path(out)/'timeline.csv');e=pd.read_csv(Path(out)/'events.csv')
            assert np.allclose(t[['home_win','draw','away_win']].sum(axis=1),1)
            assert len(p)==23 and p['waa'].notna().all()
            assert p.loc[p.player_id==101,'xg_assisted'].iloc[0]>0
            assert p.loc[p.player_id==101,'teammate_uplift'].notna().all()
            assert (e['win_before'].between(0,1)&e['win_after'].between(0,1)).all()
    finally:build.fetch=old
    print('Synthetic smoke test passed. No synthetic results retained.')
if __name__=='__main__':main()
