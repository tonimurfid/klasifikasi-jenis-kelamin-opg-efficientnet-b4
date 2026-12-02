// Node-only orchestration checks. No Google APIs or network calls are made.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const crypto=require('node:crypto');
const original=fs.readFileSync(path.join(__dirname,'Code.gs'),'utf8');
const columns=['case_id','original_drive_file_id','overlay_drive_file_id','anonymization_reviewed','blinding_reviewed','overlay_target','overlay_verified'];
function row(i,ready=false){return {case_id:'K'+String(i).padStart(2,'0'),original_drive_file_id:ready?'orig_file_'+String(i).padStart(4,'0'):'',overlay_drive_file_id:ready?'over_file_'+String(i).padStart(4,'0'):'',anonymization_reviewed:String(ready),blinding_reviewed:String(ready),overlay_target:'predicted',overlay_verified:String(ready)};}
function context(source=original,rows=null){
 const state={forms:[],properties:new Map(),files:[],logs:[],failClosedMessage:false,failItemAt:null};
 const csv=rows?[columns.join(','),...rows.map(r=>columns.map(k=>r[k]).join(','))].join('\n'):'';
 const properties={getProperty:k=>state.properties.get(k)||null,setProperty:(k,v)=>state.properties.set(k,v)};
 const drive={getFileById:id=>({getBlob:()=>({getDataAsString:()=>csv,getContentType:()=> 'image/png',setName(){return this;}})}),createFile:(...args)=>{state.files.push(args);return {getId:()=> 'private-order-file'};}};
 function form(title){
  const f={id:'form-'+state.forms.length,title,published:false,accepting:false,items:[],getId(){return this.id;},
   getEditUrl(){return 'https://example.test/'+this.id+'/edit';},getPublishedUrl(){return 'https://example.test/'+this.id+'/view';},
   isPublished(){return this.published;},isAcceptingResponses(){return this.accepting;},
   setPublished(v){this.published=v;return this;},setAcceptingResponses(v){this.accepting=v;return this;},
   getItems(){return this.items;},getResponses(){return this.responses||[];}};
  for(const name of ['setIsQuiz','setCollectEmail','setShuffleQuestions','setProgressBar','setPublishingSummary','setShowLinkToRespondAgain','setDescription'])f[name]=function(v){this[name+'Value']=v;return this;};
  f.setCustomClosedFormMessage=function(v){if(state.failClosedMessage)throw new Error('Simulated unsupported custom closed message');this.message=v;return this;};
  for(const kind of ['TextItem','CheckboxItem','MultipleChoiceItem','PageBreakItem','SectionHeaderItem','ImageItem'])f['add'+kind]=function(){
   const item={kind,id:this.items.length,getId(){return this.id;},getTitle(){return this.Title||'';}};
   item['as'+kind]=()=>item;
   for(const field of ['Title','HelpText','ChoiceValues','Required','Image','Width'])item['set'+field]=function(v){
    if(field==='Title' && state.failItemAt===this.id)throw new Error('Simulated item failure');this[field]=v;return this;};this.items.push(item);return item;};
  return f;
 }
 const ctx={console:{log:s=>state.logs.push(JSON.parse(s))},Utilities:{parseCsv:s=>s.trim().split(/\r?\n/).map(l=>l.split(',')),DigestAlgorithm:{SHA_256:'sha256'},computeDigest:(algorithm,s)=>Array.from(crypto.createHash('sha256').update(s).digest())},
   DriveApp:drive,PropertiesService:{getScriptProperties:()=>properties},LockService:{getScriptLock:()=>({tryLock:()=>true,releaseLock(){}})},
   FormApp:{create:(title,published)=>{assert.equal(published,false);const f=form(title);state.forms.push(f);return f;},openById:id=>state.forms.find(f=>f.id===id)}};
 vm.createContext(ctx);vm.runInContext(source,ctx);return {ctx,state};
}
const tests=[];
function test(name,fn){fn();tests.push(name);}
test('default creates 16 anonymous sections, 48 case questions, and stays unpublished',()=>{
 const {ctx,state}=context();const r=ctx.createGradcamDraft();const f=state.forms[0];
 assert.equal(r.case_count,16);assert.equal(r.ready_image_pairs,0);assert.equal(f.published,false);assert.equal(f.accepting,false);
 assert.equal(f.items.filter(x=>x.kind==='PageBreakItem').length,16);
 assert.equal(f.items.filter(x=>x.kind==='CheckboxItem').length,16);assert.equal(f.items.filter(x=>x.kind==='MultipleChoiceItem').length,16);
 assert.equal(f.items.filter(x=>x.kind==='TextItem').length,17);
 assert.equal(f.items.filter(x=>x.kind==='SectionHeaderItem').length,16);
 assert.equal(f.setCollectEmailValue,false);assert.equal(f.setPublishingSummaryValue,false);
 const second=ctx.createGradcamDraft();assert.equal(state.forms.length,1);assert.equal(second.edit_url,r.edit_url);
 const order=JSON.parse(state.files[0][1]).cases.map(x=>x.case_id);assert.notEqual(order.join(','),Array.from({length:16},(_,i)=>row(i+1).case_id).join(','));
 const again=context();again.ctx.createGradcamDraft();assert.deepEqual(JSON.parse(again.state.files[0][1]).cases.map(x=>x.case_id),order);
});
test('strict manifest rejects researcher columns, repeated IDs and ground-truth target',()=>{
 const {ctx}=context();const rows=Array.from({length:16},(_,i)=>row(i+1));
 const bad=rows.map(r=>({...r,actual_label:'1'}));assert.throws(()=>ctx.validateRows_(bad),/rahasia/);
 const duplicate=rows.map(r=>({...r}));duplicate[15].case_id='K01';assert.throws(()=>ctx.validateRows_(duplicate),/unik/);
 const wrong=rows.map(r=>({...r}));wrong[0].overlay_target='ground_truth';assert.throws(()=>ctx.validateRows_(wrong),/prediksi/);
 assert.throws(()=>ctx.parseManifest_('case_id,actual_label\nK01,1'),/tujuh kolom/);
});
test('reviewed pairs embed two images each without secret captions',()=>{
 const code=original.replace("MANIFEST_DRIVE_FILE_ID: ''","MANIFEST_DRIVE_FILE_ID: 'manifest-file-123'");
 const {ctx,state}=context(code,Array.from({length:16},(_,i)=>row(i+1,true)));
 const result=ctx.createGradcamDraft();assert.equal(result.ready_image_pairs,16);
 const images=state.forms[0].items.filter(x=>x.kind==='ImageItem');assert.equal(images.length,32);
 for(const item of images){assert.match(item.Title,/^K\d\d — /);assert.doesNotMatch(item.Title,/fkg|iium|selected|1103|benar|salah|male|female/i);}
 assert.equal(state.forms[0].published,false);
});
test('strict ready-only mode creates nothing when assets are pending',()=>{
 const {ctx,state}=context(original.replace('ALLOW_PLACEHOLDER_DRAFT: true','ALLOW_PLACEHOLDER_DRAFT: false'));
 assert.throws(()=>ctx.createGradcamDraft(),/belum lengkap/);assert.equal(state.forms.length,0);
});
test('optional closed-message failure does not stop questionnaire',()=>{
 const {ctx,state}=context();state.failClosedMessage=true;
 const result=ctx.createGradcamDraft();assert.equal(result.status,'DRAFT_WITH_PLACEHOLDERS');
 assert.equal(state.forms[0].items.length,81);assert.ok(state.logs.some(x=>x.warning));
});
test('resume from an empty legacy INCOMPLETE_DRAFT uses same form',()=>{
 const {ctx,state}=context();const f=ctx.FormApp.create('Legacy draft',false);
 state.properties.set('GRADCAM_FORM_fkg-gradcam-16-v1',f.id);
 state.properties.set('GRADCAM_FORM_fkg-gradcam-16-v1_STATUS','INCOMPLETE_DRAFT');
 const result=ctx.createGradcamDraft();assert.equal(result.status,'DRAFT_WITH_PLACEHOLDERS');
 assert.equal(state.forms.length,1);assert.equal(f.items.length,81);
});
test('resume after a partially configured item avoids duplicates',()=>{
 const {ctx,state}=context();state.failItemAt=7;
 assert.throws(()=>ctx.createGradcamDraft(),/Simulated item failure/);
 assert.equal(state.forms[0].items.length,8);
 assert.equal(state.properties.get('GRADCAM_FORM_fkg-gradcam-16-v1_STATUS'),'INCOMPLETE_DRAFT');
 state.failItemAt=null;const result=ctx.createGradcamDraft();assert.equal(result.status,'DRAFT_WITH_PLACEHOLDERS');
 assert.equal(state.forms.length,1);assert.equal(state.forms[0].items.length,81);
});
test('live or responded incomplete forms are never changed',()=>{
 for(const which of ['published','responses'])for(const status of ['INCOMPLETE_DRAFT','BUILDING']){
  const {ctx,state}=context();const f=ctx.FormApp.create('Existing',false);
  state.properties.set('GRADCAM_FORM_fkg-gradcam-16-v1',f.id);
  state.properties.set('GRADCAM_FORM_fkg-gradcam-16-v1_STATUS',status);
  if(which==='published')f.published=true;else f.responses=[{}];
  assert.throws(()=>ctx.createGradcamDraft(),/sudah memiliki respons/);
  assert.equal(f.items.length,0);if(which==='published')assert.equal(f.published,true);
 }
});
test('untracked legacy items and changed managed order are not overwritten',()=>{
 const {ctx,state}=context();const f=ctx.FormApp.create('Legacy',false);f.addTextItem().setTitle('Manual');
 state.properties.set('GRADCAM_FORM_fkg-gradcam-16-v1',f.id);
 state.properties.set('GRADCAM_FORM_fkg-gradcam-16-v1_STATUS','INCOMPLETE_DRAFT');
 assert.throws(()=>ctx.createGradcamDraft(),/tanpa rekaman/);assert.equal(f.items[0].Title,'Manual');
 const second=context();second.state.failItemAt=7;
 assert.throws(()=>second.ctx.createGradcamDraft(),/Simulated/);
 second.state.failItemAt=null;second.state.forms[0].items.reverse();
 assert.throws(()=>second.ctx.createGradcamDraft(),/diubah di luar/);
});
console.log('PASS '+tests.length+' Apps Script mock checks: '+tests.join('; '));
