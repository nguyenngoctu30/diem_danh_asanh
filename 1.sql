-- =====================================================================
-- NÂNG CẤP v3: lưu API camera + gán ghế ↔ học sinh
-- Chạy trong Supabase: SQL Editor -> New query -> dán toàn bộ -> Run
-- (Chạy lại nhiều lần vẫn an toàn)
-- =====================================================================

-- 1) Cài đặt chung (web lưu địa chỉ API Cloudflare + khoá API vào đây,
--    nên mở web trên máy/điện thoại nào cũng tự nhận, không phải nhập lại)
create table if not exists public.app_settings (
  key        text primary key,
  value      text not null default '',
  updated_at timestamptz not null default now()
);

-- 2) Ghế nào (id từ app.py: s1..s16) thuộc học sinh nào (uid thẻ RFID)
create table if not exists public.seat_assignments (
  seat_id    text primary key,
  uid        text not null,
  updated_at timestamptz not null default now()
);

-- 3) Quyền cho web (dùng anon key giống các bảng students/scans)
alter table public.app_settings     enable row level security;
alter table public.seat_assignments enable row level security;

drop policy if exists "settings all"    on public.app_settings;
create policy "settings all"    on public.app_settings     for all to anon using (true) with check (true);

drop policy if exists "seat_assign all" on public.seat_assignments;
create policy "seat_assign all" on public.seat_assignments for all to anon using (true) with check (true);

grant select, insert, update, delete on public.app_settings     to anon;
grant select, insert, update, delete on public.seat_assignments to anon;

-- Làm mới cache API
notify pgrst, 'reload schema';
