from llama_index.core import QueryBundle, Response

class WrappedQueryEngine:
    def __init__(self, real_engine):
        self.real_engine = real_engine

    def query(self, query_input):
        """
        Allow RouterQueryEngine to call .query() properly.
        Supports both QueryBundle and plain string.
        """
        if isinstance(query_input, QueryBundle):
            user_query = query_input.query_str
        elif isinstance(query_input, str):
            user_query = query_input
        else:
            raise ValueError(f"Unsupported query input type: {type(query_input)}")

        # Call original query_engine function
        raw_result = self.real_engine(user_query)

        answer = raw_result["answer"]
        retrieved_nodes = raw_result.get("retrieved_nodes", [])

        # Build real Node objects from retrieved nodes
        # nodes = []
        # for node_dict in retrieved_nodes:
        #     node = Node(
        #         text=node_dict.get("text", ""),
        #         metadata=node_dict.get("metadata", {})  # if available
        #     )
        #     nodes.append(node)

        # Return Response object
        response = Response(response=answer, source_nodes=retrieved_nodes)
        return response