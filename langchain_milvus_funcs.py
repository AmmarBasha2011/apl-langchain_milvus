"""مولّد تلقائياً — مكتبة langchain_milvus لـ APL.

مكتبة langchain_milvus للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية langchain_milvus، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

LANGCHAIN_MILVUS_FUNCS = {
    "لانجتشين_ميلفوس_ريتريفيرس_زيليز_كلاود_بيبيلين_ريتريفير_زيليز_كلاود_بيبيلين_ريتريفير": "langchain_milvus.retrievers.zilliz_cloud_pipeline_retriever.ZillizCloudPipelineRetriever",
    "لانجتشين_ميلفوس_ريتريفيرس_زيليز_كلاود_بيبيلين_ريتريفير_زيليز_كلاود_بيبيلين_ريتريفير_أضف_تيكستس": "langchain_milvus.retrievers.zilliz_cloud_pipeline_retriever.ZillizCloudPipelineRetriever.add_texts",
    "لانجتشين_ميلفوس_ريتريفيرس_زيليز_كلاود_بيبيلين_ريتريفير_زيليز_كلاود_بيبيلين_ريتريفير_أضف_دوك_ورل": "langchain_milvus.retrievers.zilliz_cloud_pipeline_retriever.ZillizCloudPipelineRetriever.add_doc_url",
    "لانجتشين_ميلفوس_ريتريفيرس_زيليز_كلاود_بيبيلين_ريتريفير_زيليز_كلاود_بيبيلين_ريتريفير_احذف": "langchain_milvus.retrievers.zilliz_cloud_pipeline_retriever.ZillizCloudPipelineRetriever.delete",
    "لانجتشين_ميلفوس_ريتريفيرس_زيليز_كلاود_بيبيلين_ريتريفير_زيليز_كلاود_بيبيلين_ريتريفير_موديل_بوست_ينيت": "langchain_milvus.retrievers.zilliz_cloud_pipeline_retriever.ZillizCloudPipelineRetriever.model_post_init",
    "لانجتشين_ميلفوس_ريتريفيرس_ميلفوس_هيبريد_سيرتش_ميلفوس_كوليكتيون_هيبريد_سيرتش_ريتريفير": "langchain_milvus.retrievers.milvus_hybrid_search.MilvusCollectionHybridSearchRetriever",
    "لانجتشين_ميلفوس_ريتريفيرس_ميلفوس_هيبريد_سيرتش_ميلفوس_كوليكتيون_هيبريد_سيرتش_ريتريفير_موديل_بوست_ينيت": "langchain_milvus.retrievers.milvus_hybrid_search.MilvusCollectionHybridSearchRetriever.model_post_init",
    "لانجتشين_ميلفوس_ريتريفيرس_ميلفوس_هيبريد_سيرتش_ميلفوس_كوليكتيون_هيبريد_سيرتش_ريتريفير_هيبريد_سيرتش": "langchain_milvus.retrievers.milvus_hybrid_search.MilvusCollectionHybridSearchRetriever.hybrid_search",
    "لانجتشين_ميلفوس_فونكتيون_BM_25_بويلت_ين_فونكتيون": "langchain_milvus.function.BM25BuiltInFunction",
    "لانجتشين_ميلفوس_فونكتيون_BM_25_بويلت_ين_فونكتيون_جلب_ينبوت_فيلد_ستشيما_كوارجس": "langchain_milvus.function.BM25BuiltInFunction.get_input_field_schema_kwargs",
    "لانجتشين_ميلفوس_فونكتيون_أساس_ميلفوس_بويلت_ين_فونكتيون": "langchain_milvus.function.BaseMilvusBuiltInFunction",
    "لانجتشين_ميلفوس_فونكتيون_نص_يمبيدينج_بويلت_ين_فونكتيون": "langchain_milvus.function.TextEmbeddingBuiltInFunction",
    "لانجتشين_ميلفوس_فيكتورستوريس_زيليز_زيليز": "langchain_milvus.vectorstores.zilliz.Zilliz",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_كوسين_سيميلاريتي": "langchain_milvus.vectorstores.milvus.cosine_similarity",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ماكسيمال_مارجينال_ريليفانك": "langchain_milvus.vectorstores.milvus.maximal_marginal_relevance",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس": "langchain_milvus.vectorstores.milvus.Milvus",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_أسقط": "langchain_milvus.vectorstores.milvus.Milvus.drop",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_أضف_تيكستس": "langchain_milvus.vectorstores.milvus.Milvus.add_texts",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_أضف_دوكومينتس": "langchain_milvus.vectorstores.milvus.Milvus.add_documents",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_أضف_يمبيدينجس": "langchain_milvus.vectorstores.milvus.Milvus.add_embeddings",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_أقصى_مارجينال_ريليفانك_سيرتش": "langchain_milvus.vectorstores.milvus.Milvus.max_marginal_relevance_search",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_أقصى_مارجينال_ريليفانك_سيرتش_حسب_فيكتور": "langchain_milvus.vectorstores.milvus.Milvus.max_marginal_relevance_search_by_vector",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اجيت_بكس": "langchain_milvus.vectorstores.milvus.Milvus.aget_pks",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_احذف": "langchain_milvus.vectorstores.milvus.Milvus.delete",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اد_تيكستس": "langchain_milvus.vectorstores.milvus.Milvus.aadd_texts",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اد_دوكومينتس": "langchain_milvus.vectorstores.milvus.Milvus.aadd_documents",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اد_يمبيدينجس": "langchain_milvus.vectorstores.milvus.Milvus.aadd_embeddings",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اديليت": "langchain_milvus.vectorstores.milvus.Milvus.adelete",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اسيرتش_حسب_ميتاداتا": "langchain_milvus.vectorstores.milvus.Milvus.asearch_by_metadata",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اسيميلاريتي_سيرتش": "langchain_milvus.vectorstores.milvus.Milvus.asimilarity_search",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اسيميلاريتي_سيرتش_حسب_فيكتور": "langchain_milvus.vectorstores.milvus.Milvus.asimilarity_search_by_vector",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اسيميلاريتي_سيرتش_ويث_سكور": "langchain_milvus.vectorstores.milvus.Milvus.asimilarity_search_with_score",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اسيميلاريتي_سيرتش_ويث_سكور_حسب_فيكتور": "langchain_milvus.vectorstores.milvus.Milvus.asimilarity_search_with_score_by_vector",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_افروم_تيكستس": "langchain_milvus.vectorstores.milvus.Milvus.afrom_texts",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اماكس_مارجينال_ريليفانك_سيرتش": "langchain_milvus.vectorstores.milvus.Milvus.amax_marginal_relevance_search",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اماكس_مارجينال_ريليفانك_سيرتش_حسب_فيكتور": "langchain_milvus.vectorstores.milvus.Milvus.amax_marginal_relevance_search_by_vector",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_اوبسيرت": "langchain_milvus.vectorstores.milvus.Milvus.aupsert",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_جلب_بكس": "langchain_milvus.vectorstores.milvus.Milvus.get_pks",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_سيرتش_حسب_ميتاداتا": "langchain_milvus.vectorstores.milvus.Milvus.search_by_metadata",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_سيميلاريتي_سيرتش": "langchain_milvus.vectorstores.milvus.Milvus.similarity_search",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_سيميلاريتي_سيرتش_حسب_فيكتور": "langchain_milvus.vectorstores.milvus.Milvus.similarity_search_by_vector",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_سيميلاريتي_سيرتش_ويث_سكور": "langchain_milvus.vectorstores.milvus.Milvus.similarity_search_with_score",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_سيميلاريتي_سيرتش_ويث_سكور_حسب_فيكتور": "langchain_milvus.vectorstores.milvus.Milvus.similarity_search_with_score_by_vector",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_فروم_تيكستس": "langchain_milvus.vectorstores.milvus.Milvus.from_texts",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_ميلفوس_وبسيرت": "langchain_milvus.vectorstores.milvus.Milvus.upsert",
    "لانجتشين_ميلفوس_وتيلس_سبارس_BM_25_سبارس_يمبيدينج": "langchain_milvus.utils.sparse.BM25SparseEmbedding",
    "لانجتشين_ميلفوس_وتيلس_سبارس_BM_25_سبارس_يمبيدينج_يمبيد_دوكومينتس": "langchain_milvus.utils.sparse.BM25SparseEmbedding.embed_documents",
    "لانجتشين_ميلفوس_وتيلس_سبارس_BM_25_سبارس_يمبيدينج_يمبيد_كويري": "langchain_milvus.utils.sparse.BM25SparseEmbedding.embed_query",
    "لانجتشين_ميلفوس_وتيلس_سبارس_أساس_سبارس_يمبيدينج": "langchain_milvus.utils.sparse.BaseSparseEmbedding",
    "لانجتشين_ميلفوس_وتيلس_سبارس_أساس_سبارس_يمبيدينج_ايمبيد_دوكومينتس": "langchain_milvus.utils.sparse.BaseSparseEmbedding.aembed_documents",
    "لانجتشين_ميلفوس_وتيلس_سبارس_أساس_سبارس_يمبيدينج_ايمبيد_كويري": "langchain_milvus.utils.sparse.BaseSparseEmbedding.aembed_query",
    "لانجتشين_ميلفوس_وتيلس_سبارس_أساس_سبارس_يمبيدينج_يمبيد_دوكومينتس": "langchain_milvus.utils.sparse.BaseSparseEmbedding.embed_documents",
    "لانجتشين_ميلفوس_وتيلس_سبارس_أساس_سبارس_يمبيدينج_يمبيد_كويري": "langchain_milvus.utils.sparse.BaseSparseEmbedding.embed_query",
}

LANGCHAIN_MILVUS_CONSTS = {
    "لانجتشين_ميلفوس_فونكتيون_TEXT_FIELD": "langchain_milvus.function.TEXT_FIELD",
    "لانجتشين_ميلفوس_فونكتيون_سبارس_فيكتور_FIELD": "langchain_milvus.function.SPARSE_VECTOR_FIELD",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_TEXT_FIELD": "langchain_milvus.vectorstores.milvus.TEXT_FIELD",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_بريماري_FIELD": "langchain_milvus.vectorstores.milvus.PRIMARY_FIELD",
    "لانجتشين_ميلفوس_فيكتورستوريس_ميلفوس_فيكتور_FIELD": "langchain_milvus.vectorstores.milvus.VECTOR_FIELD",
    "لانجتشين_ميلفوس_وتيلس_كونستانت_TEXT_FIELD": "langchain_milvus.utils.constant.TEXT_FIELD",
    "لانجتشين_ميلفوس_وتيلس_كونستانت_بريماري_FIELD": "langchain_milvus.utils.constant.PRIMARY_FIELD",
    "لانجتشين_ميلفوس_وتيلس_كونستانت_سبارس_فيكتور_FIELD": "langchain_milvus.utils.constant.SPARSE_VECTOR_FIELD",
    "لانجتشين_ميلفوس_وتيلس_كونستانت_فيكتور_FIELD": "langchain_milvus.utils.constant.VECTOR_FIELD",
}

IMPORT_MODULES = ['langchain_milvus', 'langchain_milvus.function', 'langchain_milvus.retrievers.milvus_hybrid_search', 'langchain_milvus.retrievers.zilliz_cloud_pipeline_retriever', 'langchain_milvus.utils.constant', 'langchain_milvus.utils.sparse', 'langchain_milvus.vectorstores.milvus', 'langchain_milvus.vectorstores.zilliz']
IMPORT_CHECK = r"(?<![\w.])(?:langchain_milvus)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

LANGCHAIN_MILVUS_HELP = [
    "# langchain_milvus - مكتبة langchain_milvus للغة APL",
]

_LANGCHAIN_MILVUS_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _langchain_milvus_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in LANGCHAIN_MILVUS_CONSTS:
        return LANGCHAIN_MILVUS_CONSTS[word]
    if word in LANGCHAIN_MILVUS_FUNCS:
        return LANGCHAIN_MILVUS_FUNCS[word] + (open_paren or "")
    return match.group(0)


def LANGCHAIN_MILVUS_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _LANGCHAIN_MILVUS_TOKEN.sub(_langchain_milvus_replace, text)
