// probe30b_limit.cjs —— 测30B本地能力上限：20步逆推、精确计数、大数计算
const http=require("http");
function ask(q){
  return new Promise((res)=>{
    const body=JSON.stringify({model:"qwen3:30b-a3b",messages:[{role:"user",content:q+"\n只答数字。"}],stream:false});
    const req=http.request({host:"127.0.0.1",port:11434,path:"/api/chat",method:"POST",headers:{"Content-Type":"application/json","Content-Length":Buffer.byteLength(body)}},r=>{
      let d="";r.on("data",c=>d+=c);r.on("end",()=>{try{res(JSON.parse(d).message.content)}catch(e){res("")}});
    });
    req.on("error",e=>res(""));
    req.write(body);req.end();
  });
}
const qs=[
  ["一个数，加1，乘2，减3，加4，乘2，减5，加6，乘2，减7，加8，乘2，减9，加10，乘2，减11，加12，乘2，减13，加14，乘2，结果等于 638，这个数是多少？", 3],
  ["「我书的有我笔包里我」里有几个「我」？", 3],
  ["「山山水水山山山水」里有几个「山」？", 6],
  ["9876 乘 5432 等于多少？", 53646432],
  ["12345 乘 6789 等于多少？", 83810205],
];
(async()=>{
  let ok=0;
  for(const [q,exp] of qs){
    const a=await ask(q);
    const m=a.match(/-?\d+/g); const got=m?Number(m[m.length-1]):null;
    if(got===exp) ok++;
    console.log(q.slice(0,16)+" → 答"+got+" 期望"+exp+(got===exp?" 对":" 错"));
  }
  console.log("30B 本地能力：%d/%d" % (ok, qs.length));
})();
