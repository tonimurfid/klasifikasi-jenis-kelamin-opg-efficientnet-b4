/** Telaah tambahan FKG. No public sharing, no automatic publishing. */
const CONFIG = Object.freeze({
  VERSION: 'fkg-gradcam-16-v1',
  MANIFEST_DRIVE_FILE_ID: '', // CSV: ONLY the seven reviewer-manifest columns.
  ORDER_SEED: 20261117,
  ALLOW_PLACEHOLDER_DRAFT: true
});
const MANIFEST_COLUMNS = ['case_id','original_drive_file_id','overlay_drive_file_id',
  'anonymization_reviewed','blinding_reviewed','overlay_target','overlay_verified'];
const ANATOMY_OPTIONS = [
  'Gigi dan prosesus alveolaris maksila',
  'Gigi dan prosesus alveolaris mandibula',
  'Korpus mandibula',
  'Ramus dan angulus mandibula',
  'Kondilus mandibula',
  'Prosesus koronoideus mandibula',
  'Maksila dan palatum',
  'Daerah sinus maksilaris',
  'Lainnya (jelaskan pada alasan penilaian)',
  'Di luar struktur anatomi',
  'Tidak dapat ditentukan'
];

function mulberry32_(seed) {
  let state = seed >>> 0;
  return function() {
    state = (state + 0x6D2B79F5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function orderedCases_(rows, seed) {
  const list = rows.slice().sort((a,b) => a.case_id.localeCompare(b.case_id));
  const random = mulberry32_(seed);
  for (let i=list.length-1; i>0; i--) {
    const j=Math.floor(random()*(i+1)); [list[i],list[j]]=[list[j],list[i]];
  }
  return list;
}
function isTrue_(value) { return String(value).trim().toLowerCase()==='true'; }

function parseManifest_(csvText) {
  const matrix=Utilities.parseCsv(csvText);
  if (!matrix.length) throw new Error('Manifest kosong.');
  const header=matrix.shift().map(s => s.replace(/^\uFEFF/,'').trim());
  if (header.length!==MANIFEST_COLUMNS.length || new Set(header).size!==header.length ||
      !MANIFEST_COLUMNS.every(k=>header.includes(k))) {
    throw new Error('Gunakan manifest penilai tujuh kolom, BUKAN researcher_mapping.csv.');
  }
  const rows=matrix.filter(r=>r.some(x=>String(x).trim()!==''));
  if (rows.some(r=>r.length!==header.length)) throw new Error('Lebar baris CSV tidak konsisten.');
  return validateRows_(rows.map(r=>Object.fromEntries(header.map((k,i)=>[k,String(r[i]).trim()]))));
}
function validateRows_(rows) {
  if (rows.length!==16) throw new Error('Manifest harus memuat 16 posisi kasus, termasuk posisi kosong yang dilaporkan.');
  const ids=rows.map(r=>r.case_id);
  if (new Set(ids).size!==16 || !Array.from({length:16},(_,i)=>'K'+String(i+1).padStart(2,'0')).every(id=>ids.includes(id))) {
    throw new Error('ID kasus wajib unik K01–K16.');
  }
  rows.forEach(r=>{
    if (Object.keys(r).some(k=>!MANIFEST_COLUMNS.includes(k))) throw new Error('Kolom rahasia tidak boleh masuk manifest penilai.');
    if (r.overlay_target!=='predicted') throw new Error('Overlay wajib menargetkan kelas prediksi; jangan memakai ulang peta kelas acuan.');
    ['anonymization_reviewed','blinding_reviewed','overlay_verified'].forEach(k=>{
      if (!['true','false'].includes(String(r[k]).toLowerCase())) throw new Error(r.case_id+': nilai pemeriksaan harus true/false.');
    });
  });
  return rows;
}
function placeholderManifest_() {
  return validateRows_(Array.from({length:16},(_,i)=>({case_id:'K'+String(i+1).padStart(2,'0'),
    original_drive_file_id:'',overlay_drive_file_id:'',anonymization_reviewed:'false',
    blinding_reviewed:'false',overlay_target:'predicted',overlay_verified:'false'})));
}
function loadRows_() {
  return CONFIG.MANIFEST_DRIVE_FILE_ID
    ? parseManifest_(DriveApp.getFileById(CONFIG.MANIFEST_DRIVE_FILE_ID).getBlob().getDataAsString('UTF-8'))
    : placeholderManifest_();
}
function caseImages_(row) {
  const missing=[];
  ['anonymization_reviewed','blinding_reviewed','overlay_verified'].forEach(k=>{if(!isTrue_(row[k])) missing.push(k);});
  if (!row.original_drive_file_id || !row.overlay_drive_file_id) missing.push('Drive file IDs');
  // A filename change or metadata removal alone does not certify anonymization.
  if (missing.length) return {ready:false,reason:missing.join(', ')};
  try {
    const ids=[row.original_drive_file_id,row.overlay_drive_file_id];
    if (ids.some(id=>!/^[A-Za-z0-9_-]{10,}$/.test(id))) throw new Error('Gunakan ID berkas Drive, bukan URL.');
    if (ids[0]===ids[1]) throw new Error('Radiograf dan overlay tidak boleh menunjuk berkas yang sama.');
    const blobs=ids.map((id,index)=>{
      const blob=DriveApp.getFileById(id).getBlob();
      if (!['image/png','image/jpeg'].includes(blob.getContentType())) throw new Error('Gambar harus PNG/JPEG.');
      return blob.setName(row.case_id+(index?'_overlay.png':'_radiograf.png'));
    });
    return {ready:true,original:blobs[0],overlay:blobs[1]};
  } catch(error) {return {ready:false,reason:String(error)};}
}
function logLinks_(form, extra) {
  const result=Object.assign({edit_url:form.getEditUrl(),respondent_url:form.getPublishedUrl(),
    published:form.isPublished(),accepting_responses:form.isAcceptingResponses()},extra||{});
  console.log(JSON.stringify(result,null,2)); return result;
}

function buildItems_(rows, imagePairs) {
  const plans=[{kind:'TextItem',title:'Kode penilai',help:'Gunakan kode yang diberikan peneliti; jangan menuliskan identitas pasien.',required:true}];
  rows.forEach((row,index)=>{
    const images=imagePairs[index];
    plans.push({kind:'PageBreakItem',title:'Kasus '+row.case_id,
      help:'Amati pasangan gambar dari radiograf panoramik gigi yang sama. Tidak ada jawaban anatomi yang telah ditetapkan sebagai kunci benar.'});
    if(images.ready) {
      plans.push({kind:'ImageItem',title:row.case_id+' — Radiograf panoramik gigi tanpa heatmap',blob:images.original});
      plans.push({kind:'ImageItem',title:row.case_id+' — Overlay Grad-CAM',blob:images.overlay});
    } else {
      plans.push({kind:'SectionHeaderItem',title:row.case_id+' — PLACEHOLDER GAMBAR',
        help:'DRAF: pasangan radiograf panoramik gigi dan overlay belum tersedia atau belum lolos pemeriksaan peneliti. Jangan melakukan penilaian kasus ini.'});
    }
    plans.push({kind:'CheckboxItem',title:row.case_id+' — Area anatomi mana yang paling menonjol pada heatmap?',
      choices:ANATOMY_OPTIONS,required:true,
      help:'Boleh memilih lebih dari satu area. Jika memilih “Tidak dapat ditentukan”, jangan memilih area lain. Pilih “Di luar struktur anatomi” bila sorotan terutama pada padding, tulisan, penanda, atau tepi gambar; jelaskan pada alasan.'});
    plans.push({kind:'MultipleChoiceItem',title:row.case_id+' — Seberapa relevan area yang disorot untuk estimasi jenis kelamin dari radiograf panoramik gigi?',
      choices:['Relevan','Sebagian relevan','Tidak relevan','Tidak dapat dinilai'],required:true});
    plans.push({kind:'TextItem',title:row.case_id+' — Apa alasan penilaian tersebut?',
      help:'Sebutkan dasar anatomis atau temuan yang memengaruhi penilaian, misalnya aktivasi pada artefak. Jika tidak dapat dinilai, jelaskan keterbatasannya.',required:true});
  });
  return plans;
}

function signature_(rows,imagePairs) {
  const text=JSON.stringify({rows:rows,ready:imagePairs.map(p=>p.ready),
    order_seed:CONFIG.ORDER_SEED,anatomy:ANATOMY_OPTIONS,schema:2});
  return Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256,text)
    .map(b=>(b & 255).toString(16).padStart(2,'0')).join('');
}

/** Read-only diagnosis; does not publish, add or delete anything. */
function diagnoseGradcamDraft() {
  const p=PropertiesService.getScriptProperties();const key='GRADCAM_FORM_'+CONFIG.VERSION;
  const id=p.getProperty(key);
  if(!id) throw new Error('Belum ada Form pada VERSION ini.');
  const form=FormApp.openById(id);
  return logLinks_(form,{status:p.getProperty(key+'_STATUS'),item_count:form.getItems().length,
    last_stage:p.getProperty(key+'_STAGE'),last_error:p.getProperty(key+'_ERROR'),
    order_mapping_file_id:p.getProperty(key+'_ORDER_FILE')});
}

/** Create or safely resume an empty/managed incomplete draft. Never delete. */
function createGradcamDraft() {
  const lock=LockService.getScriptLock();
  if(!lock.tryLock(30000)) throw new Error('Pembuatan lain sedang berjalan.');
  let form;
  let safeToMutate=false;
  const properties=PropertiesService.getScriptProperties();
  const key='GRADCAM_FORM_'+CONFIG.VERSION;
  let stage='load_existing';
  try {
    const existing=properties.getProperty(key);
    if(existing) {
      form=FormApp.openById(existing);
      const status=properties.getProperty(key+'_STATUS');
      if(status==='DRAFT_IMAGES_READY' || status==='DRAFT_WITH_PLACEHOLDERS') {
        return logLinks_(form,{status:status,item_count:form.getItems().length,
          order_mapping_file_id:properties.getProperty(key+'_ORDER_FILE'),note:'Draf lengkap dipertahankan; tidak ditambah ulang.'});
      }
      // No mutation until safety checks have succeeded.
      if(form.isPublished() || form.isAcceptingResponses() || form.getResponses().length) {
        throw new Error('Tidak melanjutkan Form yang terbuka atau sudah memiliki respons. Gunakan VERSION baru.');
      }
      if(!properties.getProperty(key+'_ITEM_IDS') && form.getItems().length) {
        throw new Error('Draf lama sudah berisi item tanpa rekaman resume. Tidak dihapus/diubah; gunakan VERSION baru.');
      }
    }
    stage='load_manifest';
    const rows=orderedCases_(loadRows_(),CONFIG.ORDER_SEED);
    const imagePairs=rows.map(caseImages_);
    if (!CONFIG.ALLOW_PLACEHOLDER_DRAFT && imagePairs.some(p=>!p.ready)) {
      throw new Error('Ada gambar/pemeriksaan belum lengkap. Draf placeholder nonaktif; tidak ada form dibuat.');
    }
    const signature=signature_(rows,imagePairs);
    const savedSignature=properties.getProperty(key+'_SIGNATURE');
    if(savedSignature && savedSignature!==signature) throw new Error('Manifest/urutan/pengaturan berubah; gunakan VERSION baru.');
    const plans=buildItems_(rows,imagePairs);
    const ids=JSON.parse(properties.getProperty(key+'_ITEM_IDS') || '[]');
    if(form) {
      const current=form.getItems().map(item=>String(item.getId()));
      if(JSON.stringify(current)!==JSON.stringify(ids.map(String))) throw new Error('Isi/urutan item diubah di luar script. Tidak dihapus; gunakan VERSION baru.');
    }
    const configured=Number(properties.getProperty(key+'_CONFIGURED_COUNT') || '0');
    if(!Number.isInteger(configured) || configured<0 || configured>ids.length || ids.length>plans.length) {
      throw new Error('Rekaman progres tidak konsisten; gunakan VERSION baru.');
    }
    if(form) {
      const current=form.getItems();
      for(let i=0;i<configured;i++) {
        if(current[i].getTitle()!==plans[i].title) throw new Error('Judul item diubah di luar script; gunakan VERSION baru.');
      }
    }
    safeToMutate=true;
    stage='initialize_draft';
    if(!form) {
      // Explicit unpublished creation. No live fallback.
      form=FormApp.create('DRAF — Telaah Kewajaran Anatomis Grad-CAM pada Radiograf Panoramik Gigi',false);
      properties.setProperty(key,form.getId());
    }
    properties.setProperty(key+'_SIGNATURE',signature);
    properties.setProperty(key+'_ITEM_IDS',JSON.stringify(ids));
    properties.setProperty(key+'_STATUS','BUILDING');
    form.setPublished(false);form.setAcceptingResponses(false);
    form.setIsQuiz(false).setCollectEmail(false).setShuffleQuestions(false)
      .setProgressBar(true).setPublishingSummary(false).setShowLinkToRespondAgain(false);
    form.setDescription('Form ini digunakan oleh dokter gigi dari FKG untuk menelaah kewajaran anatomis area yang disorot Grad-CAM dalam penelitian estimasi jenis kelamin dari radiograf panoramik gigi. '
      +'Setiap kasus menampilkan radiograf tanpa heatmap dan overlay dari radiograf yang sama, dengan orientasi/cakupan yang sesuai. Warna hangat menunjukkan nilai relatif lebih tinggi pada peta, bukan diagnosis atau bukti kausal. '
      +'Skala warna dinormalisasi per citra; intensitas warna tidak dibandingkan sebagai besar pengaruh absolut antarkasus. '
      +'Label, prediksi, kebenaran klasifikasi, skenario, dan sumber data tidak ditampilkan. Penilaian ini merupakan telaah kewajaran anatomis, bukan gold standard lokalisasi karena belum tersedia anotasi area rujukan independen. '
      +'Jangan mencoba mengidentifikasi pasien. Draf ini belum dipublikasikan atau menerima jawaban.');
    // Nonessential setting: failure must not prevent questionnaire creation.
    try {form.setCustomClosedFormMessage('Draf sedang ditinjau peneliti. Penilaian belum dibuka.');}
    catch(optionalError) {console.log(JSON.stringify({warning:'Pesan penutupan tidak diatur; draf tetap tertutup.',detail:String(optionalError)}));}
    const currentItems=form.getItems();
    plans.forEach((plan,index)=>{
      if(index<configured) return; // Resume only unfinished work, including image uploads.
      stage='item_'+(index+1)+'/'+plans.length+' '+plan.kind;
      properties.setProperty(key+'_STAGE',stage);
      let item;
      if(index<ids.length) item=currentItems[index]['as'+plan.kind]();
      else {
        item=form['add'+plan.kind]();
        ids.push(item.getId());
        properties.setProperty(key+'_ITEM_IDS',JSON.stringify(ids));
      }
      item.setTitle(plan.title);
      if(plan.help) item.setHelpText(plan.help);
      if(plan.choices) item.setChoiceValues(plan.choices);
      if(plan.required!==undefined) item.setRequired(plan.required);
      if(plan.blob) item.setImage(plan.blob).setWidth(640);
      properties.setProperty(key+'_CONFIGURED_COUNT',String(index+1));
    });
    stage='save_order_mapping';properties.setProperty(key+'_STAGE',stage);
    const order=rows.map((row,index)=>({display_order:index+1,case_id:row.case_id,
      images_ready:imagePairs[index].ready,missing_input:imagePairs[index].ready?'':imagePairs[index].reason}));
    if(!properties.getProperty(key+'_ORDER_FILE')) {
      const mapping=DriveApp.createFile('PRIVATE_'+CONFIG.VERSION+'_order_'+form.getId()+'.json',
        JSON.stringify({form_id:form.getId(),order_seed:CONFIG.ORDER_SEED,cases:order},null,2),'application/json');
      properties.setProperty(key+'_ORDER_FILE',mapping.getId());
    }
    properties.setProperty(key+'_STAGE','COMPLETE');properties.setProperty(key+'_ERROR','');
    properties.setProperty(key+'_STATUS',imagePairs.every(p=>p.ready)?'DRAFT_IMAGES_READY':'DRAFT_WITH_PLACEHOLDERS');
    return logLinks_(form,{status:properties.getProperty(key+'_STATUS'),order_mapping_file_id:properties.getProperty(key+'_ORDER_FILE'),
      case_count:16,ready_image_pairs:imagePairs.filter(p=>p.ready).length,
      note:'Link responden belum aktif untuk pengisian. Review dan publikasi manual setelah persetujuan.'});
  } catch(error) {
    properties.setProperty(key+'_ERROR',JSON.stringify({stage:stage,message:String(error),stack:error.stack||''}));
    // Do not modify an existing live/responded form rejected by safety checks.
    if(form && safeToMutate && properties.getProperty(key+'_STATUS')==='BUILDING') {
      try {form.setAcceptingResponses(false);form.setPublished(false);} catch(closeError) {
        console.log(JSON.stringify({error:'Pemeriksaan status draf diperlukan',detail:String(closeError)}));
      }
      properties.setProperty(key+'_STATUS','INCOMPLETE_DRAFT');
    }
    console.log(JSON.stringify({error:String(error),stage:stage,form_id:form?form.getId():null}));
    throw error;
  } finally {lock.releaseLock();}
}
