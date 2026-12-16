export interface RagCitation { citation:number; title:string; channel:string; url:string; platform:string; score:number }
export interface RagAnswer { answer:string; citations:RagCitation[]; grounded:boolean }
export async function askRag(question:string, base=""):Promise<RagAnswer>{
  const r=await fetch(base+"/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({question,rag:true})});
  if(!r.ok) throw new Error("RAG "+r.status); return r.json();
}
