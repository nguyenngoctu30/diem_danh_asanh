grant usage on schema public to anon;

grant select, insert, update, delete on public.students to anon;
grant select, insert                 on public.scans    to anon;

grant usage, select on all sequences in schema public to anon;
