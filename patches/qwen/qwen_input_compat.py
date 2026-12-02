"""Normalize Qwen effort aliases before template AND reasoning parser.
Only input transport is adapted. Model outputs and verification are untouched.
"""
import json

def normalize(body):
 if not isinstance(body,dict):return body,False
 kw=body.get('chat_template_kwargs')
 if kw is not None and not isinstance(kw,dict):return body,False
 kw=kw or {};effort=body.get('reasoning_effort')
 if effort is None:effort=kw.get('reasoning_effort')
 if not isinstance(effort,str) or effort not in ('none','off','high','max','minimal'):return body,False
 out=dict(body);kw=dict(kw)
 if effort in ('none','off'):
  out.pop('reasoning_effort',None);kw.pop('reasoning_effort',None);kw['enable_thinking']=False
 else:
  canonical={'high':'xhigh','max':'xhigh','minimal':'low'}[effort]
  if out.get('reasoning_effort') is not None:out['reasoning_effort']=canonical
  kw['reasoning_effort']=canonical
 out['chat_template_kwargs']=kw
 return out,True

class ReasoningInput:
 def __init__(self,app):self.app=app
 async def __call__(self,scope,receive,send):
  if scope['type']!='http' or scope.get('method')!='POST' or scope.get('path') not in ('/v1/chat/completions','/tokenize'):
   return await self.app(scope,receive,send)
  events=[]
  while True:
   event=await receive();events.append(event)
   if event['type']!='http.request' or not event.get('more_body',False):break
  if events[-1]['type']=='http.request':
   raw=b''.join(e.get('body',b'') for e in events)
   try:
    body,changed=normalize(json.loads(raw))
    if changed:
     raw=json.dumps(body,ensure_ascii=False,separators=(',',':')).encode('utf-8')
     scope=dict(scope);scope['headers']=[(k,v) for k,v in scope.get('headers',[]) if k.lower()!=b'content-length']+[(b'content-length',str(len(raw)).encode())]
     events=[{'type':'http.request','body':raw,'more_body':False}]
   except (ValueError,UnicodeError):pass
  iterator=iter(events)
  async def replay():
   try:return next(iterator)
   except StopIteration:return await receive()
  return await self.app(scope,replay,send)
