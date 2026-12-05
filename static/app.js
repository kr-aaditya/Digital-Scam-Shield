document.addEventListener('DOMContentLoaded',()=>{
  // dark mode toggle (initial theme is set by the inline script in base.html <head>)
  const tb=document.getElementById('themeToggle');
  if(tb)tb.addEventListener('click',()=>{
    const root=document.documentElement,n=root.getAttribute('data-bs-theme')==='dark'?'light':'dark';
    root.setAttribute('data-bs-theme',n);try{localStorage.setItem('theme',n)}catch(e){}
  });
  document.querySelectorAll('[data-count]').forEach(el=>{
    const end=parseFloat(el.dataset.count),suffix=el.dataset.suffix||'';let t0=null;
    const step=t=>{t0??=t;const p=Math.min((t-t0)/900,1);el.textContent=Math.round(end*p)+suffix;if(p<1)requestAnimationFrame(step)};
    requestAnimationFrame(step);
  });
  setTimeout(()=>document.querySelectorAll('[data-w]').forEach(b=>b.style.width=b.dataset.w+'%'),150);
  document.querySelectorAll('.gauge[data-risk]').forEach(g=>{
    const end=parseFloat(g.dataset.risk),num=g.querySelector('.pct');let t0=null;
    const step=t=>{t0??=t;const p=Math.min((t-t0)/1100,1),v=end*p;g.style.setProperty('--p',v);num.textContent=Math.round(v)+'%';if(p<1)requestAnimationFrame(step)};
    requestAnimationFrame(step);
  });
  const ty=document.querySelector('.typing');
  if(ty){const words=JSON.parse(ty.dataset.words);let w=0,c=0,del=false;
    const tick=()=>{const full=words[w];ty.textContent=full.slice(0,c);
      if(!del&&c++===full.length){del=true;return setTimeout(tick,1400)}
      if(del&&--c===0){del=false;w=(w+1)%words.length}
      setTimeout(tick,del?40:80)};tick();}
  const box=document.getElementById('scanText'),cnt=document.getElementById('charCount');
  if(box&&cnt){const u=()=>cnt.textContent=box.value.length+' characters';box.addEventListener('input',u);u();}
  document.querySelectorAll('.sample-btn').forEach(b=>b.addEventListener('click',()=>{box.value=b.dataset.text;box.dispatchEvent(new Event('input'));box.focus();}));
  const f=document.getElementById('scanForm');
  if(f)f.addEventListener('submit',()=>document.getElementById('overlay').classList.add('show'));
  const chips=document.querySelectorAll('.chip'),items=document.querySelectorAll('.hist-item'),q=document.getElementById('histSearch');
  let lvl='all';
  const apply=()=>items.forEach(i=>{const okL=lvl==='all'||i.dataset.level===lvl,okQ=!q||i.dataset.text.includes(q.value.toLowerCase());i.style.display=okL&&okQ?'':'none'});
  chips.forEach(c=>c.addEventListener('click',()=>{chips.forEach(x=>x.classList.remove('active'));c.classList.add('active');lvl=c.dataset.level;apply()}));
  if(q)q.addEventListener('input',apply);
  // smart box: live "will be checked as" badge (mirrors ml/detect.py)
  const badge=document.getElementById('detectBadge');
  if(badge){
    const JOB=/\b(job|jobs|hiring|vacancy|position|salary|ctc|lpa|resume|cv|interview|internship|intern|recruit\w*|apply|applicant|candidate|work from home|wfh|role|stipend|offer letter|employee|joining)\b/gi;
    const NAME={job:'Fake Job / Internship',url:'URL / QR / UPI',sms:'SMS / Phishing Text'};
    const img=document.getElementById('scanImage');
    const detect=(t,hasImg)=>{t=t.trim();if(hasImg)return'url';if(!t)return null;if(/^upi:/i.test(t))return'url';
      if(!/\s/.test(t)&&/^(https?:\/\/|www\.)\S+$|^[a-z0-9-]+(\.[a-z0-9-]+)+(\/\S*)?$/i.test(t))return'url';
      const w=new Set((t.match(JOB)||[]).map(x=>x.toLowerCase()));
      return(w.size>=2&&t.split(/\s+/).length>=20)?'job':'sms';};
    const upd=()=>{const pick=document.querySelector('input[name=module]:checked').value;
      const m=pick!=='auto'?pick:detect(box.value,img&&img.files.length>0);
      badge.querySelector('span').textContent=m?(pick==='auto'?'Detected: ':'You chose: ')+NAME[m]:'Waiting for input';};
    box.addEventListener('input',upd);img.addEventListener('change',upd);
    document.querySelectorAll('input[name=module]').forEach(r=>r.addEventListener('change',upd));
    document.querySelectorAll('.sample-btn').forEach(b=>b.addEventListener('click',()=>setTimeout(upd,0)));upd();
  }
});
