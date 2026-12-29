import type { Archive } from "./archive";
import type { Finding } from "./notebook";

export interface Entry {
  id: string;
  date: string;
  topic: string;
  title: string;
  href: string;
  related: string[];
  outcome?: Finding["outcome"];
  summary?: string;
}
export interface Group {
  date: string;
  topic: string;
  items: Entry[];
}

export function timeline(archive: Archive, selected: Finding[], topics: Record<string,string>) {
  const records = new Map<string, Entry>();
  for (const f of archive.findings) {
    records.set(f.id, {id:f.id,date:f.date,title:f.title,topic:topics[f.id]!,href:"/research/archive/#"+f.id,related:f.related});
  }
  for (const f of selected) {
    const previous = records.get(f.id);
    records.set(f.id, {id:f.id,date:previous?.date ?? f.date,title:f.title,topic:topics[f.id]!,href:"/research/archive/#"+f.id,
      outcome:f.outcome,summary:f.result,related:[...new Set([...(previous?.related ?? []), ...f.related])]});
  }
  const byCell = new Map<string,Group>();
  const ordered = [...records.values()].sort((a,b)=>a.date.localeCompare(b.date)||a.id.localeCompare(b.id));
  for (const item of ordered) {
    if (!item.topic) throw new Error("Missing research topic for "+item.id);
    const key = item.date+" "+item.topic;
    let group = byCell.get(key);
    if (!group) {
      group={date:item.date,topic:item.topic,items:[]};
      byCell.set(key,group);
    }
    group.items.push(item);
  }
  const calendar: string[] = [];
  for(let t=Date.parse(ordered[0]!.date); t<=Date.parse(ordered[ordered.length-1]!.date); t+=86400000){
    calendar.push(new Date(t).toISOString().slice(0,10));
  }
  return {calendar, groups:[...byCell.values()], size:records.size};
}
