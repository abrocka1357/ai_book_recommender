import streamlit as st
import pandas as pd
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity

# Настройка страницы
st.set_page_config(page_title="AI Рекомендатор Литературы", page_icon="📚", layout="centered")

st.title("📚 AI Рекомендатор Литературы")
st.markdown("Введите тему, жанр или название книги, и ИИ подберет для вас наиболее подходящую литературу.")

# Функция загрузки модели и пересчета матрицы
@st.cache_resource
def load_model():
    if os.path.exists("model.pkl"):
        with open("model.pkl", "rb") as f:
            data = pickle.load(f)
            
        tfidf = data['tfidf']
        df = data['df']
        
        # Пересчитываем матрицу сходства на лету (занимает ~1 секунду)
        tfidf_matrix = tfidf.transform(df['processed_title'])
        cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        
        return tfidf, cosine_sim, df
    else:
        return None, None, None

tfidf, cosine_sim, df = load_model()

if df is not None:
    st.sidebar.header("ℹ️ О проекте")
    st.sidebar.info("Приложение использует TF-IDF и косинусное сходство для поиска похожих книг.")
    st.sidebar.markdown(f"**Всего книг в базе:** {len(df)}")

    st.markdown("---")
    user_input = st.text_input("🔍 Введите тему или название (например: 'Python', 'History', 'Harry Potter'):", "")

    if st.button("Найти литературу", type="primary"):
        if not user_input.strip():
            st.warning("Пожалуйста, введите запрос.")
        else:
            with st.spinner("ИИ анализирует базу..."):
                title_lower = user_input.lower()
                matches = df[df['original_title'].str.lower().str.contains(title_lower, na=False)]
                
                if len(matches) == 0:
                    st.warning(f"Точных совпадений не найдено. Вот топ-5 книг по рейтингу:")
                    recs = df.nlargest(5, 'average_rating')[['original_title', 'authors', 'average_rating']].copy()
                    recs['Сходство (%)'] = "N/A"
                else:
                    idx = matches.index[0]
                    book_title = df.loc[idx, 'original_title']
                    st.success(f"Опорная книга: **{book_title}**\n\nПохожие рекомендации:")
                    
                    sim_scores = list(enumerate(cosine_sim[idx]))
                    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
                    sim_scores = sim_scores[1:6] # Топ-5
                    
                    book_indices = [i[0] for i in sim_scores]
                    similarity_scores = [i[1] for i in sim_scores]
                    
                    recs = df.iloc[book_indices][['original_title', 'authors', 'average_rating', 'ratings_count']].copy()
                    recs['Сходство (%)'] = [f"{s * 100:.1f}%" for s in similarity_scores]
                    recs.index = range(1, 6)

                st.markdown("### 📖 Рекомендации:")
                for i, row in recs.iterrows():
                    with st.container():
                        st.markdown(f"**{i}. {row['original_title']}**")
                        st.markdown(f"👤 *Автор:* {row['authors']}")
                        col1, col2 = st.columns(2)
                        with col1: st.markdown(f"⭐ *Рейтинг:* {row['average_rating']}")
                        with col2: st.markdown(f"📊 *Оценок:* {row['ratings_count']:,}")
                        st.markdown(f"🎯 *Похожесть:* **{row['Сходство (%)']}**")
                        st.markdown("---")
else:
    st.error("Файл model.pkl не найден!")

st.markdown("---")
st.caption("Проект: ИИ для подбора литературы. Стек: Python, Scikit-Learn, Streamlit.")