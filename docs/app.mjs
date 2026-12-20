import {predictRow} from './predictor.mjs';
const $=id=>document.getElementById(id),number=(n,dp=2)=>Number(n).toLocaleString('en-US',{minimumFractionDigits:dp,maximumFractionDigits:dp}),val=id=>Number($(id).value);
const titles={predict:'Price predictor',market:'Market insights',model:'Model performance',about:'About the project'};
function route(){const tab=location.hash.slice(1) in titles?location.hash.slice(1):'predict';document.querySelectorAll('.page').forEach(p=>p.hidden=p.id!==tab);document.querySelectorAll('.nav').forEach(a=>{a.classList.toggle('active',a.dataset.page===tab);if(a.dataset.page===tab)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')});$('breadcrumb').textContent=titles[tab];window.scrollTo(0,0)}
window.addEventListener('hashchange',route);route();
let d,m,apiMode=false,requestId=0;
const setOptions=(el,options,selected)=>{el.replaceChildren(...options.map(v=>{const o=document.createElement('option');o.textContent=v;o.value=v;return o}));if(options.includes(selected))el.value=selected};
const node=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n};
function neighbourhood(selected){setOptions($('neighbourhood'),d.locations.filter(x=>x.neighbourhood_group_cleansed===$('district').value).map(x=>x.neighbourhood_cleansed),selected)}
function properties(selected){const rt=$('room').value;let a=d.categories.property_type.filter(p=>rt==='Shared room'?p.startsWith('Shared room'):rt==='Hotel room'?p.startsWith('Room in '):rt==='Private room'?p.startsWith('Private room')||p.startsWith('Room in '):!p.startsWith('Private room')&&!p.startsWith('Shared room')&&!p.startsWith('Room in '));setOptions($('property'),a,selected)}
function distance(lat,lon,Lat,Lon){const r=Math.PI/180;return 12742*Math.asin(Math.sqrt(Math.sin((lat-Lat)*r/2)**2+Math.cos(lat*r)*Math.cos(Lat*r)*Math.sin((lon-Lon)*r/2)**2))}
function row(){const loc=d.locations.find(x=>x.neighbourhood_group_cleansed===$('district').value&&x.neighbourhood_cleansed===$('neighbourhood').value);const n=val('reviews'),rating=$('rating').value===''?null:val('rating');const a={...d.defaults,room_type:$('room').value,property_type:$('property').value,neighbourhood_group_cleansed:$('district').value,neighbourhood_cleansed:$('neighbourhood').value,latitude:loc.latitude,longitude:loc.longitude,accommodates:val('guests'),bedrooms_extracted:val('bedrooms'),beds:val('beds'),bathrooms_extracted:val('baths'),shared_bathroom:Number($('shared').checked),minimum_nights:val('nights'),availability_ratio:val('availability')/365,instant_bookable:Number($('instant').checked),number_of_reviews:n,log_reviews:Math.log1p(n),has_reviews:Number(n>0),review_scores_rating:n===0?null:rating,rating_missing:Number(n===0||rating===null)};a.guests_per_bed=a.accommodates/a.beds;a.log_minimum_nights=Math.log1p(a.minimum_nights);a.long_term_listing=Number(a.minimum_nights>=30);a.distance_km=distance(a.latitude,a.longitude,52.516275,13.377704);a.distance_alexanderplatz=distance(a.latitude,a.longitude,52.5219,13.4132);a.distance_central_station=distance(a.latitude,a.longitude,52.5251,13.3694);if(n===0){a.reviews_per_month=null;Object.keys(a).filter(x=>x.startsWith('review_scores_')).forEach(x=>a[x]=null)}return a}
function bar(target,label,v,max,highlight=false,extra='',rank=false){const n=node('div',rank?'rank-row':'bar-row');const lab=node('div','',label);if(extra)lab.append(node('small','',extra));const track=node('div','bar-track');const fill=node('div','bar-fill'+(highlight?' highlight':''));fill.style.width=Math.min(100,100*v/max)+'%';track.append(fill);n.append(lab,track,node('div','bar-val',number(v,1)));target.append(n)}
async function calculate(){
 if((!m&&!apiMode)||!$('property-form').reportValidity())return;
 const token=++requestId;
 $('submit').disabled=true;
 $('form-message').textContent='Calculating…';
 try{
  const a=row();let price,counts,values,b;
  if(apiMode){
   const payload={district:a.neighbourhood_group_cleansed,neighbourhood:a.neighbourhood_cleansed,room_type:a.room_type,property_type:a.property_type,guests:a.accommodates,bedrooms:a.bedrooms_extracted,beds:a.beds,baths:a.bathrooms_extracted,shared_bathroom:Boolean(a.shared_bathroom),minimum_nights:a.minimum_nights,availability_365:val('availability'),instant_bookable:Boolean(a.instant_bookable),reviews:a.number_of_reviews,rating:a.review_scores_rating};
   const response=await fetch('api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
   if(!response.ok)throw Error('Prediction API returned '+response.status);
   const result=await response.json();price=result.price;counts=result.scenarios.map(x=>x.guests);values=result.scenarios.map(x=>x.price);b=result.benchmark;
  }else{
   price=predictRow(m,d,a);
   counts=[...new Set([1,2,4,6,8,a.accommodates])].sort((a,b)=>a-b);
   values=counts.map(g=>predictRow(m,d,{...a,accommodates:g,guests_per_bed:g/a.beds}));
   b=d.market.find(x=>x.neighbourhood_group_cleansed===a.neighbourhood_group_cleansed&&x.room_type===a.room_type);
  }
  if(token!==requestId)return;
  if(!Number.isFinite(price))throw Error('Prediction was not finite');
  $('prediction').textContent=number(price);
  $('property-summary').textContent=a.room_type+' · '+a.accommodates+' guests · '+a.neighbourhood_cleansed;
  $('benchmark').textContent=b?number(b.median):'No sample';
  $('comparison').textContent=b?(price>=b.median?'+':'')+number((price-b.median)/b.median*100,0)+'%':'N/A';
  $('comparison').title=b?b.count+' listings in benchmark':'No matching historical sample';
  const chart=$('scenario-chart');chart.replaceChildren();
  counts.forEach((g,i)=>bar(chart,g+' guest'+(g===1?'':'s'),values[i],Math.max(1,...values)*1.05,g===a.accommodates));
  $('form-message').textContent=apiMode?'Estimate calculated by the Python prediction API.':'Estimate calculated by the original model in your browser.';
 }catch(e){if(token===requestId)$('form-message').textContent='Unable to estimate. Please check your inputs and server connection.';console.error(e)}
 finally{if(token===requestId)$('submit').disabled=false}
}
function reset(){ $('property-form').reset();$('district').value='Mitte';neighbourhood('Alexanderplatz');$('room').value='Entire home/apt';properties('Entire rental unit');$('rating').disabled=false;calculate()}
function renderMarket(){let filter=$('market-filter').value;const a=filter==='all'?d.districts:d.market.filter(r=>r.room_type===filter).sort((a,b)=>b.median-a.median);let target=$('district-chart');target.replaceChildren();let max=Math.max(...a.map(x=>x.median))*1.04;a.forEach((x,i)=>bar(target,x.neighbourhood_group_cleansed,x.median,max,i===0,number(x.count,0)+' listings',true));}
function charts(){setOptions($('market-filter'),['all',...d.categories.room_type],'all');$('market-filter').options[0].textContent='All room types';renderMarket();$('market-filter').addEventListener('change',renderMarket);const rt=$('room-chart');d.rooms.forEach(x=>{const el=node('div','room-row'),top=node('div','room-top');top.append(node('b','',x.room_type),node('span','',number(x.median,1)));const track=node('div','bar-track'),fill=node('div','bar-fill highlight');fill.style.width=(100*x.count/d.counts.valid)+'%';track.append(fill);el.append(top,track,node('small','',number(x.count,0)+' listings · '+number(100*x.count/d.counts.valid,1)+'%'));rt.append(el)});let table=$('market-table'),head=node('thead'),tr=node('tr');['District',...d.categories.room_type].forEach(x=>tr.append(node('th','',x)));head.append(tr);let body=node('tbody');d.districts.forEach(x=>{let r=node('tr');r.append(node('td','',x.neighbourhood_group_cleansed));d.categories.room_type.forEach(s=>{let entry=d.market.find(y=>y.room_type===s&&y.neighbourhood_group_cleansed===x.neighbourhood_group_cleansed);r.append(node('td','',entry?number(entry.median,1):'—'))});body.append(r)});table.append(head,body);
 const models=d.model_comparison.map(r=>[r.Model,r['CV MAE']]);models.forEach(([n,v],i)=>bar($('model-chart'),n,v,80,i===0,'',true));bar($('baseline-chart'),'Tuned CatBoost',d.metrics.MAE,d.baseline.MAE,true,'',true);bar($('baseline-chart'),'Dummy baseline',d.baseline.MAE,d.baseline.MAE,false,'',true);$('improvement').textContent=number(100*(1-d.metrics.MAE/d.baseline.MAE),1)+'%';}
async function init(){try{
 const load=async path=>{const r=await fetch(path);if(!r.ok)throw Error(path);return r.json()};
 d=await load('data.json');
 try{const response=await fetch('api/health',{cache:'no-store'});if(response.ok&&response.headers.get('content-type')?.includes('application/json')){const health=await response.json();apiMode=health.status==='ok'&&health.engine==='python_catboost';}}catch{}
 if(!apiMode)m=await load('model.json');
 $('engine-label').textContent=apiMode?'Python API · original model':'Browser · original model';
 ['header-mae','error-mae','metric-mae'].forEach(id=>$(id).textContent=number(d.metrics.MAE));$('metric-rmse').textContent=number(d.metrics.RMSE);$('metric-r2').textContent=number(d.metrics.R2,3);setOptions($('district'),d.categories.neighbourhood_group_cleansed,'Mitte');setOptions($('room'),d.categories.room_type,'Entire home/apt');$('district').addEventListener('change',()=>neighbourhood());$('room').addEventListener('change',()=>properties());$('reviews').addEventListener('input',()=>{$('rating').disabled=val('reviews')===0});$('property-form').addEventListener('submit',e=>{e.preventDefault();calculate()});$('reset').addEventListener('click',reset);$('submit').disabled=false;charts();reset();}catch(e){$('form-message').textContent='The model could not be loaded. Please reload the page.';console.error(e)}}
init();
