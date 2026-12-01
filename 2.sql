-- =====================================================================
-- NÂNG CẤP v2: lớp học, vào/ra theo ngày, sĩ số, xóa để test
-- Chạy trong Supabase: SQL Editor -> New query -> dán toàn bộ -> Run
-- (Chạy lại nhiều lần vẫn an toàn)
-- Quy tắc: mỗi ngày (giờ Việt Nam) lượt quét đầu tiên = VÀO, lượt kế tiếp = RA,
--          cứ thế luân phiên. Quét lặp trong 10 giây bị coi là quét trùng.
-- =====================================================================

-- 1) Cột mới
alter table students add column if not exists class_name text not null default '12A3';
alter table scans    add column if not exists direction  text check (direction in ('in','out'));

create index if not exists scans_uid_created_idx on scans (uid, created_at desc);

-- 2) Cho phép web xóa lịch sử quét (để test lại nhiều lần)
drop policy if exists "scans delete" on scans;
create policy "scans delete" on scans for delete to anon using (true);
grant delete on public.scans to anon;

-- 3) Hàm trả về sĩ số + danh sách quét gần nhất của một lớp
create or replace function class_status(p_class text default '12A3')
returns jsonb
language plpgsql
security definer
set search_path = public
as $$
declare
  d0        timestamptz := date_trunc('day', now() at time zone 'Asia/Ho_Chi_Minh') at time zone 'Asia/Ho_Chi_Minh';
  v_total   int;
  v_present int;
  v_recent  jsonb;
begin
  select count(*) into v_total from students where class_name = p_class;

  -- "Có mặt" = học sinh có lượt quét cuối cùng trong ngày là VÀO
  select count(*) into v_present from (
    select distinct on (sc.uid) sc.uid, sc.direction
    from scans sc join students st on st.uid = sc.uid
    where st.class_name = p_class and sc.created_at >= d0 and sc.direction is not null
    order by sc.uid, sc.created_at desc
  ) last_scan
  where last_scan.direction = 'in';

  -- 4 lượt quét gần nhất trong ngày của lớp (mới nhất trước)
  select coalesce(jsonb_agg(jsonb_build_object('n', n, 'd', d, 't', t) order by ts desc), '[]'::jsonb)
  into v_recent
  from (
    select st.name as n,
           sc.direction as d,
           to_char(sc.created_at at time zone 'Asia/Ho_Chi_Minh', 'HH24:MI') as t,
           sc.created_at as ts
    from scans sc join students st on st.uid = sc.uid
    where st.class_name = p_class and sc.created_at >= d0 and sc.direction is not null
    order by sc.created_at desc
    limit 4
  ) x;

  return jsonb_build_object('class', p_class, 'total', v_total, 'present', v_present, 'recent', v_recent);
end;
$$;

-- 4) Hàm xử lý một lượt quét thẻ: ghi vào/ra và trả về mọi thứ ESP32 cần hiển thị
create or replace function scan_card(p_uid text, p_class text default '12A3', p_device text default null)
returns jsonb
language plpgsql
security definer
set search_path = public
as $$
declare
  v_uid      text := upper(trim(p_uid));
  v_student  students%rowtype;
  v_last     scans%rowtype;
  v_has_last boolean := false;
  v_dir      text;
  v_dup      boolean := false;
  d0         timestamptz := date_trunc('day', now() at time zone 'Asia/Ho_Chi_Minh') at time zone 'Asia/Ho_Chi_Minh';
begin
  select * into v_student from students where uid = v_uid;

  if not found then
    -- Thẻ lạ: vẫn ghi lại để web hiện ra cho bạn gán tên
    insert into scans (uid, device, direction) values (v_uid, p_device, null);
    return jsonb_build_object('known', false, 'uid', v_uid) || class_status(p_class);
  end if;

  select * into v_last from scans
  where uid = v_uid and direction is not null and created_at >= d0
  order by created_at desc
  limit 1;
  v_has_last := found;

  if v_has_last and v_last.created_at > now() - interval '10 seconds' then
    v_dir := v_last.direction;      -- quét lặp: giữ nguyên, không ghi thêm
    v_dup := true;
  else
    v_dir := case when v_has_last and v_last.direction = 'in' then 'out' else 'in' end;
    insert into scans (uid, device, direction) values (v_uid, p_device, v_dir);
  end if;

  return jsonb_build_object(
           'known', true, 'uid', v_uid,
           'name',  v_student.name, 'class', v_student.class_name,
           'dir',   v_dir,          'dup',   v_dup
         ) || class_status(p_class);
end;
$$;

grant execute on function public.class_status(text)            to anon;
grant execute on function public.scan_card(text, text, text)   to anon;

-- Làm mới cache API
notify pgrst, 'reload schema';
