import {test} from '@playwright/test'
import assert from 'node:assert/strict'
import {TemporalTracker} from '../src/temporal.js'
const d=(cls=0,box=[0,0,50,50])=>({class_id:cls,class_name:cls===0?'With Helmet':'Without Helmet',confidence:.8,box})
test('temporal warmup, conflict, disappearance and session reset',()=>{
 const t=new TemporalTracker();assert.equal(t.update([d()],0)[0].stable_class,null)
 assert.equal(t.update([d()],180)[0].stable_class,null)
 assert.equal(t.update([d()],360)[0].stable_class,0)
 assert.equal(t.update([d(1)],540)[0].stable_class,null)
 assert.deepEqual(t.update([],720),[])
 assert.equal(t.update([d()],900)[0].stable_class,null)
 t.reset();assert.equal(t.tracks.length,0)
})
test('temporal class independent association, multiple people, ambiguous boxes and expiry',()=>{
 const t=new TemporalTracker();const a=t.update([d(),d(1,[100,0,150,50])],0)
 const b=t.update([d(1,[101,0,151,50]),d(1,[1,0,51,50])],180)
 assert.equal(b[0].id,a[1].id);assert.equal(b[1].id,a[0].id)
 assert.equal(b[1].stable_class,null)
 const c=t.update([d(),d(1)],360);assert.ok(c.every(x=>x.stable_class===null))
 assert.ok(t.update([d()],1500).every(x=>x.history.length===1))
})
test('temporal never renders missing objects or stale coordinates',()=>{
 const t=new TemporalTracker();t.update([d()],0);t.update([d()],180);t.update([d()],360)
 const moved=t.update([d(0,[200,100,250,150])],540)
 assert.deepEqual(moved[0].box,[200,100,250,150]);assert.equal(moved[0].stable_class,null)
 assert.equal(t.update([],720).length,0)
})
