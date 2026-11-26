#!/usr/bin/env python3
"""Export scientific CPU figures from recorded MuJoCo states (Agg, no display/GPU)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import read_csv,new_output,write_json,digest

COLORS={'continuous2':'#2864b4','fixed2_50':'#c65b18','native50':'#27804b'}

def save(fig,out,name):
    fig.tight_layout();fig.savefig(out/(name+'.svg'));fig.savefig(out/(name+'.png'),dpi=160);plt.close(fig)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args(argv);out=new_output(a.output_dir)
    free=read_csv(a.source/'free_motion.csv');slots=read_csv(a.source/'replay_slots.csv');eps=read_csv(a.source/'replay_episodes.csv')
    fig,axs=plt.subplots(2,3,figsize=(12,7))
    for ax,period in zip(axs.flat,(20.,50.,100.,200.,400.,800.)):
      for mode,color in COLORS.items():
       for scenario,style in (('all_policy','-'),('stalls_freeze','--')):
        rr=[r for r in free if r['physics_mode']==mode and float(r['period_ms'])==period and r['scenario']==scenario]
        ax.plot([0]+[float(r['scheduler_end_s']) for r in rr],[0]+[float(r['mujoco_end_s']) for r in rr],style,color=color,label=mode+(' / freeze' if style=='--' else ''))
      ax.set(title=f'{period:g} ms requested',xlabel='scheduler time (s)',ylabel='MuJoCo physical time (s)');ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=7);save(fig,out,'f1_two_clocks')
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for mode,color in COLORS.items():
      rr=[r for r in free if r['physics_mode']==mode and float(r['period_ms'])==200 and r['scenario']=='all_policy']
      for ax,key in zip(axs,('scheduler_end_s','mujoco_end_s')):
        ax.plot([float(r[key]) for r in rr],[float(r['fall_z']) for r in rr],'.-',color=color,label=mode)
    axs[0].set(xlabel='scheduler time (s)',ylabel='falling body z (m)',title='Same scheduler time: different physical states')
    axs[1].set(xlabel='actual physical time (s)',ylabel='falling body z (m)',title='Same physical time: common dynamics')
    for ax in axs:ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,out,'f1_actual_freefall')
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for mode,color in COLORS.items():
      for scenario,style in (('stalls_advance','-'),('stalls_freeze','--')):
        rr=[r for r in free if r['physics_mode']==mode and float(r['period_ms'])==200 and r['scenario']==scenario]
        for ax,key in zip(axs,('fall_z','mover_x')):
          ax.plot([float(r['scheduler_end_s']) for r in rr],[float(r[key]) for r in rr],style,color=color,label=mode+'/'+scenario)
    axs[0].set(xlabel='scheduler time (s)',ylabel='falling body z (m)',title='Gravity during advancing/frozen stalls')
    axs[1].set(xlabel='scheduler time (s)',ylabel='constant-speed object x (m)',title='External motion follows physical time')
    for ax in axs:ax.legend(fontsize=6);ax.grid(alpha=.2)
    save(fig,out,'f1_stall_external_motion')
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,(mode,source,stall) in zip(axs,(('continuous2','table7','advance'),('fixed2_50','table7','advance'),('fixed2_50','fixed50_scheduler','advance'))):
      for platform in ('rtx4090','thor','orin'):
        rr=[r for r in slots if r['physics_mode']==mode and r['period_source']==source and r['stall_physics']==stall and r['platform']==platform and int(r['overlap_pct'])==10 and r['source']=='policy']
        ax.plot(range(len(rr)),[json.loads(r['eef_before'])[0] for r in rr],'.-',label=platform)
      ax.set(xlabel='policy action index',ylabel='scalar probe x (m)',title=mode+'\n'+source);ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,out,'f2_action_index_trajectories')
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,pct in zip(axs,(10,25,50)):
      for mode,color in COLORS.items():
        rr=[r for r in eps if r['physics_mode']==mode and r['period_source']=='table7' and r['stall_physics']=='advance' and int(r['overlap_pct'])==pct]
        ax.plot([float(r['rtt_ms']) for r in rr],[float(r['simulation_sec'])/float(r['virtual_episode_sec']) for r in rr],'.-',color=color,label=mode)
      ax.axhline(1,color='gray',lw=.5);ax.set(xlabel='virtual RTT (ms)',ylabel='physical / scheduler time',title=f'{pct}% overlap');ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,out,'f2_rtt_time_ratio')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for mode,color in COLORS.items():
      rr=[r for r in eps if r['physics_mode']==mode and r['period_source']=='table7' and r['stall_physics']=='advance' and r['platform']=='rtx4090']
      for ax,key in zip(axs,('mean_staleness_ms','mean_physical_staleness_ms')):
        ax.plot([int(r['overlap_pct']) for r in rr],[float(r[key]) for r in rr],'.-',color=color,label=mode)
    for ax,title in zip(axs,('Scheduler staleness','Physical boundary staleness')):
      ax.set(xlabel='overlap (%)',ylabel='ms',title=title+' / scripted probe');ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,out,'f2_staleness')
    write_json(out/'figure_manifest.json',{'scope':'CPU probe dynamics and scripted actions; no LIBERO success-rate estimate',
       'matplotlib':matplotlib.__version__,
       'input_sha256':{p.name:digest(p) for p in a.source.glob('*.csv')},
       'plots':sorted(p.name for p in out.glob('*.svg')),'no_paper_figure12_digitization':True})

if __name__=='__main__':main()
