import streamlit as st

from opscompanion.storage.db import list_tables, table_columns, row_count, load_table

ss = st.session_state


def render_data():
    if ss.job is not None:
        st.info("The assistant is still working in the Chat tab. Switch back to see its progress.")
    st.subheader("Browse tables")
    st.caption("Showing: " + ("your uploaded data" if "engine" in ss else "Olist demo data"))
    try:
        tables = list_tables()
    except Exception as e:
        tables = []
        st.error(f"Could not read the database: {e}")

    if not tables:
        st.info("No tables found in the active database.")
        return

    c1, c2, c3 = st.columns([3, 1, 1])
    name = c1.selectbox("Table", tables)
    page_size = c2.selectbox("Rows per page", [100, 500, 1000], index=1)
    total = row_count(name)
    pages = max(1, -(-total // page_size))
    page = c3.number_input("Page", min_value=1, max_value=pages, value=1,
                           step=1, key=f"page_{name}_{page_size}")
    df = load_table(name, limit=page_size, offset=(page - 1) * page_size)
    start_row = (page - 1) * page_size + 1
    if df.empty:
        st.caption(f"0 rows · {total:,} total")
    else:
        st.caption(f"Rows {start_row:,}–{start_row + len(df) - 1:,} of {total:,} · "
                   f"{len(df.columns)} columns · page {page}/{pages}")
    st.dataframe(df, width="stretch", hide_index=True)
    left, right = st.columns([1, 3])
    left.download_button("⬇️ Download this page (CSV)", df.to_csv(index=False),
                         f"{name}_p{page}.csv", "text/csv")
    with right.expander("Column types"):
        st.dataframe(table_columns(name), hide_index=True, width="stretch")