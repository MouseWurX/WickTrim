// The "Download PDF" button on a paper's page. It reads paper.json, which make_pdf.mjs writes beside the PDF,
// and compares the page's text with the text the PDF was made from, so an older PDF says that it is older.
(async()=>{
  const box=document.getElementById('get-pdf');
  try{
    const p=await fetch('paper.json',{cache:'no-cache'}).then(r=>r.json());
    // From the repository, because the page's own address serves these files altered. No answer means no remark.
    const old=await fetch(`${p.page}/raw/main/${p.source}`,{cache:'no-cache'}).then(async r=>{
      if(!r.ok)return false;
      let t=await r.text();
      if(p.source.endsWith('.html'))t=t.slice(t.indexOf('<main'),t.lastIndexOf('</main>'));
      const h=[...new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(t)))].map(b=>b.toString(16).padStart(2,'0')).join('');
      return h!==p.sha256;
    }).catch(()=>false);
    const a=document.createElement('a'),s=document.createElement('small');
    a.href=p.pdf;a.download=p.pdf;a.textContent='Download PDF';
    s.textContent=`Version ${p.version}, ${p.date}. ${p.pages} pages, ${p.size}.`+(old?' This page has changed since then.':'');
    a.style.cssText='display:inline-block;margin-top:16px;background:var(--ink);color:var(--bg);font-weight:600;padding:11px 20px;text-decoration:none';
    s.style.cssText='display:block;color:var(--mute);font-size:14px;margin-top:6px';
    box.append(a,s);
  }catch{box.remove()}
})();
