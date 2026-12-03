"""Add measured synthetic narration, captions and frame/request provenance.

Usage: .venv/bin/python tools/finish_submission_video.py artifacts/submission-video/<run>
Audio files are generated with macOS say (Samantha, 155 words/minute), under
artifacts/submission-video/audio. The simulation video is never reordered or sped up.
"""
import json
from pathlib import Path
import re
import subprocess
import sys


def duration(path):
    return float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration',
                 '-of','default=noprint_wrappers=1:nokey=1',str(path)]))


def stamp(t, srt=False):
    ms = round(t*1000)
    h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);s,ms=divmod(ms,1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}' if srt else f'{h}:{m:02}:{s:02}.{ms//10:02}'


def main():
    out=Path(sys.argv[1]).resolve()
    summary=json.loads((out/'summary.json').read_text())
    assert summary['result']['goal_met'] and summary['result']['marked_ok']
    assert summary['duration_s']<180
    events={e['name']:e['video_time'] for e in summary['events']}
    audio=out.parent/'audio'
    beats=[
        ('intro',.7,'Frankenbot makes robot decisions inspectable. It combines a vision language model, hierarchical agents, and MuJoCo physics in one lab. The task is to collect the green ball, leave red and blue alone, and never push a fragile crate.'),
        ('architecture',18.8,'The high level model proposes a task plan. The executive validates it, the skill agent handles navigation and recovery, and the controllers execute motion. These layers let fast local reactions run without asking the model at every step.'),
        ('fall',events['fall']+.4,'Two crates fall into the route. The skill agent tries local recovery, then reports that the green ball is unreachable.'),
        ('replan',events['replan']+6.5,'The blocked route triggers a new visual decision. The image on the right is the actual input, including the fragile marking.'),
        ('push',events['push']+.4,'The vision language model inspects the actual camera images. It identifies the fragile marking on C zero two, and chooses to push C zero one.'),
        ('result',events['complete']+.5,'The physics check confirms success. Green is in its bin. The fragile crate is preserved, and red and blue remain on the floor.'),
        ('outro',events['complete']+12.8,'Most of the project was developed in Kiro IDE using vibe mode and autopilot. Kiro helped us build the system quickly and make the robot more agentic, with observation, decisions, and recovery. Perception here is simulation assisted, and grasping uses a simplified constraint. The public GitHub repository includes the source and a downloadable test build.'),
    ]
    narration=[]
    previous=0
    for name,start,words in beats:
        file=audio/(name+'.aiff')
        if not file.is_file():
            audio.mkdir(parents=True,exist_ok=True)
            subprocess.run(['say','-v','Samantha','-r','155','-o',str(file),words],check=True)
        length=duration(file)
        assert start>=previous+.1,(name,'overlaps prior audio')
        end=start+length
        assert end<summary['duration_s'],(name,'outside video')
        narration.append(dict(id=name,start=start,end=end,text=words,audio=str(file)))
        previous=end
    (out/'narration.json').write_text(json.dumps(narration,indent=2))
    (out/'narration.txt').write_text('\n\n'.join(b['text'] for b in narration)+'\n')
    subtitles=[]
    for beat in narration:
        sentences=re.split(r'(?<=[.!?])\s+',beat['text'])
        chunks=[]
        for sentence in sentences:
            words=sentence.split();current=''
            for word in words:
                if len(current+' '+word)>132 and current:
                    chunks.append(current);current=word
                else:current=(current+' '+word).strip()
            if current:chunks.append(current)
        total=sum(len(c.split()) for c in chunks);t=beat['start']
        for chunk in chunks:
            end=t+(beat['end']-beat['start'])*len(chunk.split())/total
            subtitles.append((t,end,chunk));t=end
    (out/'narration.srt').write_text('\n\n'.join(f'{i+1}\n{stamp(a,True)} --> {stamp(b,True)}\n{t}'
                                                for i,(a,b,t) in enumerate(subtitles))+'\n')
    ass=['[Script Info]','ScriptType: v4.00+','PlayResX: 1920','PlayResY: 1080',
         '[V4+ Styles]',
         'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
         'Style: Caption,Helvetica Neue,22,&H00FFFFFF,&H00FFFFFF,&H0014100C,&H0014100C,0,0,0,0,100,100,0,0,3,3,0,2,20,20,3,1',
         'Style: Meta,Helvetica Neue,17,&H00B6AB9F,&H00B6AB9F,&H001F1913,&H001F1913,0,0,0,0,100,100,0,0,3,1,0,7,0,0,0,1',
         '[Events]','Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text']
    def dialogue(start,end,text,style='Meta',pos=None):
        prefix=(r'{\pos(%d,%d)}'%pos) if pos else ''
        ass.append(f'Dialogue: 1,{stamp(start)},{stamp(end)},{style},,0,0,0,,{prefix}{text}')
    for a,b,t in subtitles:dialogue(a,b,t,'Caption')
    metadata=[]
    for line in (out/'frames.jsonl').read_text().splitlines():
        s=json.loads(line);p=s.get('presentation') or {};a=s.get('agent') or {}
        decision=p.get('decision') or {};pending=a.get('pending_llm') or []
        label='No accepted decision yet'
        if decision:
            images=decision.get('input_frame_ids') or []
            label='Decision #'+str(decision['request_id'])+' / '+(', '.join(images) if images else 'no new image')
        if pending:label='Request #'+str(pending[0]['id'])+' in flight / '+label.lower()
        assess=p.get('assessment') or {}
        source=('Assessment #'+str(assess['request_id'])+' / '+str(assess['frame_id'])) if assess else ''
        key=(label,source)
        t=s['video_time']
        if metadata and metadata[-1]['key']==key:metadata[-1]['end']=t+.1
        else:metadata.append({'start':t,'end':t+.1,'key':key})
    for item in metadata:
        label,source=item['key']
        dialogue(item['start'],item['end'],label,pos=(1316,573))
        if source:dialogue(item['start'],item['end'],source,pos=(1316,683))
    dialogue(events['complete']+12,summary['duration_s'],'github.com/ALIZE126/kiroween-frankenbot',pos=(75,701))
    (out/'captions.ass').write_text('\n'.join(ass)+'\n')
    cmd=['ffmpeg','-hide_banner','-loglevel','warning','-y','-i',str(out/'runtime.mp4'),
         '-f','lavfi','-t',str(summary['duration_s']),'-i','anullsrc=r=48000:cl=stereo']
    for beat in narration:cmd+=['-i',beat['audio']]
    cmd+=['-i',str(out/'narration.srt')]
    filters=[]
    for i,beat in enumerate(narration):
        delay=round(beat['start']*1000)
        filters.append(f'[{i+2}:a]aresample=48000,adelay={delay}|{delay}[a{i}]')
    mix='[1:a]'+''.join(f'[a{i}]' for i in range(len(narration)))
    filters.append(mix+f'amix=inputs={len(narration)+1}:duration=first:normalize=0,alimiter=limit=0.95[mix]')
    filters.append('[0:v]drawbox=x=0:y=1052:w=iw:h=28:color=0x0c1014:t=fill,ass='+str(out/'captions.ass')+',fps=30[v]')
    cmd+=['-filter_complex',';'.join(filters),'-map','[v]','-map','[mix]','-map',f'{len(narration)+2}:s',
          '-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k',
          '-c:s','mov_text','-metadata:s:s:0','language=eng','-t',str(summary['duration_s']),
          '-movflags','+faststart',str(out/'frankenbot-kiroween-demo.mp4')]
    subprocess.run(cmd,check=True)
    print(out/'frankenbot-kiroween-demo.mp4')


if __name__=='__main__':main()
