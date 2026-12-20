// Faithful JavaScript port of the exported CatBoost tree and CTR inference.
const f=Math.fround;
const hash=(a,b)=>BigInt.asUintN(64,0x4906ba494954cb65n*(a+0x4906ba494954cb65n*BigInt(b)));
export function predictRow(m,d,row){
 const xs=d.numerical.map(k=>row[k]==null?NaN:f(row[k]));
 const cats=d.categorical.map(k=>Object.hasOwn(m.hashes,row[k])?m.hashes[row[k]]:0x7fffffff);
 const bins=[];
 m.float_feature_borders.forEach((b,i)=>{if(b.length)bins.push(b.reduce((n,x)=>n+(xs[m.float_features_index[i]]>f(x)),0))});
 m.one_hot_cat_feature_index.forEach((c,i)=>{let v=0;const h=cats[m.cat_features_index.indexOf(c)];m.one_hot_hash_values[i].forEach((a,j)=>{if(h===a)v|=j+1});bins.push(v)});
 let z=0;
 for(const g of m.model_ctrs.compressed_model_ctrs){
  let h=0n;for(const i of g.projection.transposed_cat_feature_indexes)h=hash(h,cats[i]);
  for(const p of g.projection.binarized_indexes)h=hash(h,Number(p.check_value_equal?bins[p.bin_index]===p.value:bins[p.bin_index]>=p.value));
  for(const c of g.model_ctrs){
   const t=m.model_ctrs.ctr_data.learn_ctrs[c.base_hash],bucket=t.index_hash_viewer[h.toString()];let good=0,total=0;
   if(bucket!==undefined){
    if(['BinarizedTargetMeanValue','FloatTargetMeanValue'].includes(c.base_ctr_type)){good=t.ctr_mean_history[bucket].sum;total=t.ctr_mean_history[bucket].count}
    else if(['Counter','FeatureFreq'].includes(c.base_ctr_type)){good=t.ctr_total[bucket];total=t.counter_denominator}
    else {const a=t.ctr_total.slice(bucket*t.target_classes_count,(bucket+1)*t.target_classes_count);total=a.reduce((x,y)=>x+y,0);good=c.base_ctr_type==='Buckets'?a[c.target_border_idx]:a.slice(c.target_border_idx+1).reduce((x,y)=>x+y,0)}
   }
   const v=f(f(f(f(good+c.prior_num)/f(total+c.prior_denom))+c.shift)*c.scale);
   bins.push(m.ctr_feature_borders[z++].reduce((n,b)=>n+(v>f(b)),0));
  }
 }
 let split=0,off=0,value=0;
 for(const depth of m.tree_depth){
  let leaf=0;
  for(let j=0;j<depth;j++,split++)leaf|=Number((bins[m.tree_split_feature_index[split]]^m.tree_split_xor_mask[split])>=m.tree_split_border[split])<<j;
  value+=m.leaf_values[off+leaf][0];off+=2**depth;
 }
 return Math.max(0,Math.expm1(m.scale*value+m.biases[0]));
}
